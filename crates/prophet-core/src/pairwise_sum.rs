//! numpy's pairwise float64 sum, which pandas' `mean` and `std` use.

/// Largest block numpy sums with interleaved accumulators instead of splitting it in half.
const BLOCK_SIZE: usize = 128;

/// Sum the way numpy's `ndarray.sum` does, so Prophet's statistics match bit for bit.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
  // numpy's add reduction starts from its identity, which turns a negative zero into zero.
  0.0 + sum_block(values)
}

fn sum_block(values: &[f64]) -> f64 {
  if values.len() < 8 {
    return values.iter().fold(-0.0, |sum, value| sum + value);
  }

  if values.len() <= BLOCK_SIZE {
    let (lanes, tail) = values.as_chunks::<8>();
    let mut r = lanes[0];

    for lane in &lanes[1..] {
      for (sum, value) in r.iter_mut().zip(lane) {
        *sum += value;
      }
    }

    let total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));

    return tail.iter().fold(total, |sum, value| sum + value);
  }

  let mut half = values.len() / 2;
  half -= half % 8;

  sum_block(&values[..half]) + sum_block(&values[half..])
}
