//! Wider Taylor evaluation when the fast interval straddles a rounding boundary.

#[derive(Clone, Copy)]
struct Fixed([u64; 4]);

impl Fixed {
  const ONE: Self = Self([0, 0, 0, 1]);
  // Upper limbs of pi/2, with 192 fractional bits in little-endian order.
  const PI_OVER_2: Self = Self([
    0x5204_9c11_14cf_98e8,
    0x898c_c517_01b8_39a2,
    0x921f_b544_42d1_8469,
    1,
  ]);

  fn from_phase(x: f64) -> Self {
    // The caller excludes magnitudes at or below 2^-27 and above 2^52.
    let bits = x.to_bits();
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let shift = ((bits >> 52) as usize) - (1023 + 52 - 192);
    let shifted = u128::from(mantissa) << (shift % 64);
    let mut limbs = [0; 4];
    limbs[shift / 64] = shifted as u64;
    limbs[shift / 64 + 1] = (shifted >> 64) as u64;

    Self(limbs)
  }

  fn add(self, rhs: Self) -> Self {
    let mut carry = 0;
    let mut limbs = [0; 4];

    for (i, limb) in limbs.iter_mut().enumerate() {
      let sum = u128::from(self.0[i]) + u128::from(rhs.0[i]) + carry;
      *limb = sum as u64;
      carry = sum >> 64;
    }

    Self(limbs)
  }

  fn sub(self, rhs: Self) -> Self {
    let mut borrow = false;
    let mut limbs = [0; 4];

    for (i, limb) in limbs.iter_mut().enumerate() {
      let (difference, x) = self.0[i].overflowing_sub(rhs.0[i]);
      let (difference, y) = difference.overflowing_sub(u64::from(borrow));
      *limb = difference;
      borrow = x || y;
    }

    Self(limbs)
  }

  fn pi_over_2_multiple(quadrant: u64) -> Self {
    // Include the next 64 bits so the multiplication keeps all 192
    // fractional bits even for the largest quadrant.
    let quadrant = u128::from(quadrant);
    let mut carry = (0x0417_7d4c_7627_3644 * quadrant) >> 64;
    let mut limbs = [0; 4];

    for (i, limb) in limbs.iter_mut().enumerate() {
      let product = u128::from(Self::PI_OVER_2.0[i]) * quadrant + carry;
      *limb = product as u64;
      carry = product >> 64;
    }

    Self(limbs)
  }

  fn mul(self, rhs: Self) -> Self {
    let mut wide = [0_u64; 8];

    for (i, a) in self.0.into_iter().enumerate() {
      let mut carry = 0;

      for (j, b) in rhs.0.into_iter().enumerate() {
        let product = u128::from(a) * u128::from(b) + u128::from(wide[i + j]) + carry;
        wide[i + j] = product as u64;
        carry = product >> 64;
      }

      wide[i + 4] = carry as u64;
    }

    Self([wide[3], wide[4], wide[5], wide[6]])
  }

  fn div_small(self, rhs: u32) -> Self {
    let divisor = u128::from(rhs);
    let mut remainder = 0;
    let mut limbs = [0; 4];

    for (i, limb) in limbs.iter_mut().enumerate().rev() {
      let dividend = (remainder << 64) | u128::from(self.0[i]);
      *limb = (dividend / divisor) as u64;
      remainder = dividend % divisor;
    }

    Self(limbs)
  }

  fn round(self) -> f64 {
    let Some(highest) = self.0.iter().rposition(|&limb| limb != 0) else {
      return 0.0;
    };
    let top_bit = highest * 64 + (63 - self.0[highest].leading_zeros()) as usize;
    let exponent = (1023 - 192 + top_bit) as u64;
    if top_bit <= 52 {
      return f64::from_bits((exponent << 52) | ((self.0[0] << (52 - top_bit)) & ((1 << 52) - 1)));
    }

    let round_bit = top_bit - 53;
    let index = round_bit / 64;
    let offset = round_bit % 64;
    let round_mask = 1_u64 << offset;
    let tail = self.0[index];
    let pair = (u128::from(self.0[index + 1]) << 64) | u128::from(tail);
    let mantissa = (pair >> (offset + 1)) as u64;
    // Round a halfway case toward an even mantissa.
    let round_up = tail & round_mask != 0
      && (mantissa & 1 != 0
        || tail & (round_mask - 1) != 0
        || self.0[..index].iter().any(|&limb| limb != 0));
    let bits = (exponent << 52) | (mantissa & ((1 << 52) - 1));

    f64::from_bits(bits + u64::from(round_up))
  }
}

pub(super) fn reduced_sin_cos(magnitude: f64, quadrant: u64) -> (f64, f64) {
  let phase = Fixed::from_phase(magnitude);
  let multiple = Fixed::pi_over_2_multiple(quadrant);
  let negative = phase.0.iter().rev().cmp(multiple.0.iter().rev()).is_lt();
  let reduced = if negative {
    multiple.sub(phase)
  } else {
    phase.sub(multiple)
  };
  let square = reduced.mul(reduced);
  let (mut sine_term, mut cosine_term) = (reduced, Fixed::ONE);
  let (mut sine, mut cosine) = (sine_term, cosine_term);

  for n in 1.. {
    sine_term = sine_term.mul(square).div_small((2 * n) * (2 * n + 1));
    cosine_term = cosine_term.mul(square).div_small((2 * n - 1) * (2 * n));
    if sine_term.0 == [0; 4] && cosine_term.0 == [0; 4] {
      break;
    }

    if n % 2 == 0 {
      sine = sine.add(sine_term);
      cosine = cosine.add(cosine_term);
    } else {
      sine = sine.sub(sine_term);
      cosine = cosine.sub(cosine_term);
    }
  }

  (
    if negative {
      -sine.round()
    } else {
      sine.round()
    },
    cosine.round(),
  )
}
