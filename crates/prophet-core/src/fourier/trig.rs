//! Platform-independent sine and cosine for ordinary Fourier phases.

use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};

mod fixed;

const PI_OVER_2_LOW: f64 = 6.123233995736766e-17;
const PI_OVER_2_TAIL: f64 = -1.4973849048591698e-33;
const PHASE_LIMIT: f64 = (1_u64 << 52) as f64;
const REDUCED_LIMIT: f64 = 0.786;
const TINY: f64 = 1.0 / (1_u64 << 27) as f64;

// Taylor coefficients for sin(r)/r and cos(r), after their leading 1.
// The first three corrections retain both halves of each coefficient.
const SIN: [(f64, f64); 3] = [
  (-0.16666666666666666, -9.25185853854297e-18),
  (0.008333333333333333, 1.1564823173178714e-19),
  (-0.0001984126984126984, -1.7209558293420705e-22),
];
const COS: [(f64, f64); 3] = [
  (-0.5, 0.0),
  (0.041666666666666664, 2.3129646346357427e-18),
  (-0.001388888888888889, 5.300543954373577e-20),
];
const SIN_TAIL: [f64; 6] = [
  2.7557319223985893e-06,
  -2.505210838544172e-08,
  1.6059043836821613e-10,
  -7.647163731819816e-13,
  2.8114572543455206e-15,
  -8.22063524662433e-18,
];
const COS_TAIL: [f64; 7] = [
  2.48015873015873e-05,
  -2.755731922398589e-07,
  2.08767569878681e-09,
  -1.1470745597729725e-11,
  4.779477332387385e-14,
  -1.5619206968586225e-16,
  4.110317623312165e-19,
];

type Split = (f64, f64);

pub(super) fn sin_cos(angle: f64) -> (f64, f64) {
  let magnitude = angle.abs();
  if magnitude <= TINY {
    return (angle, 1.0);
  }
  if magnitude > PHASE_LIMIT {
    return (angle.sin(), angle.cos());
  }

  // The reciprocal and multiply errors total less than 0.5, so rounding
  // can pick a neighboring quadrant.
  let mut quadrant = (magnitude * FRAC_2_PI).round() as u64;
  let mut reduced = reduce(magnitude, quadrant);
  if reduced.0.abs() > REDUCED_LIMIT {
    quadrant = if reduced.0 > 0.0 {
      quadrant + 1
    } else {
      quadrant - 1
    };
    reduced = reduce(magnitude, quadrant);
  }

  let (sine, cosine) = fast_series(reduced);

  // On |r| <= 0.786, the ordinary tails' propagated rounding and the omitted
  // terms fit within this margin. Allow for reduction error separately near 0.
  let s = unambiguous(sine, 2e-19 * reduced.0.abs() + 1e-32);
  let c = unambiguous(cosine, 2e-19);
  let (sine, cosine) = match (s, c) {
    (Some(sine), Some(cosine)) => (sine, cosine),
    _ => fixed::reduced_sin_cos(magnitude, quadrant),
  };

  let (sine, cosine) = match quadrant % 4 {
    0 => (sine, cosine),
    1 => (cosine, -sine),
    2 => (-sine, -cosine),
    _ => (-cosine, sine),
  };

  (
    if angle.is_sign_negative() {
      -sine
    } else {
      sine
    },
    cosine,
  )
}

fn reduce(magnitude: f64, quadrant: u64) -> Split {
  let n = -(quadrant as f64);
  let high = n.mul_add(FRAC_PI_2, magnitude);
  let low = n * PI_OVER_2_LOW;
  let tail = n.mul_add(PI_OVER_2_LOW, -low) + n * PI_OVER_2_TAIL;

  // For accepted remainders, the leading FMA is exact. With a nonzero
  // quadrant, cancellation leaves at most 53 bits.
  let (sum, error) = split_sum(high, low);

  split_sum(sum, error + tail)
}

fn fast_series(reduced: Split) -> (Split, Split) {
  let square = product(reduced, reduced);
  let sine_correction = product(reduced, correction(square, &SIN, &SIN_TAIL));
  let cosine_correction = correction(square, &COS, &COS_TAIL);

  (
    add_to_larger(reduced, sine_correction),
    add_to_larger((1.0, 0.0), cosine_correction),
  )
}

fn correction(square: Split, head: &[Split; 3], tail: &[f64]) -> Split {
  let tail = tail
    .iter()
    .rfold(0.0, |sum, term| square.0.mul_add(sum, *term));
  let polynomial = head.iter().rfold((tail, 0.0), |sum, &term| {
    add_to_larger(term, product(square, sum))
  });

  product(square, polynomial)
}

fn split_sum(x: f64, y: f64) -> Split {
  let sum = x + y;
  let right = sum - x;
  let error = (x - (sum - right)) + (y - right);

  (sum, error)
}

// FastTwoSum needs the first term to have the larger magnitude.
fn add_to_larger((x, x_low): Split, (y, y_low): Split) -> Split {
  let sum = x + y;
  let error = y - (sum - x);
  let low = error + (x_low + y_low);
  let high = sum + low;

  (high, low - (high - sum))
}

fn product((x, x_low): Split, (y, y_low): Split) -> Split {
  let high = x * y;
  let low = x.mul_add(y, -high) + (x * y_low + x_low * y);

  (high, low)
}

fn unambiguous((high, low): Split, error: f64) -> Option<f64> {
  let lower = high + (low - error);
  let upper = high + (low + error);

  (lower == upper).then_some(lower)
}

#[cfg(test)]
mod tests;
