//! Linear-interpolation quantiles of sorted draws, numpy's and Stan Math's default method.

/// The `probability` quantile of ascending finite `sorted`, interpolating between neighbors.
pub(crate) fn sorted_quantile(sorted: &[f64], probability: f64) -> f64 {
  quantile(sorted.len(), probability, |lower, upper| {
    (sorted[lower], sorted[upper])
  })
}

/// Find only the order statistics needed for one quantile.
pub(crate) fn select_quantile(draws: &mut [f64], probability: f64) -> f64 {
  quantile(draws.len(), probability, |lower, upper| {
    let (_, start, tail) = draws.select_nth_unstable_by(lower, f64::total_cmp);
    let end = if lower == upper {
      *start
    } else {
      *tail
        .iter()
        .min_by(|a, b| a.total_cmp(b))
        .expect("upper neighbor")
    };
    (*start, end)
  })
}

fn quantile(
  count: usize,
  probability: f64,
  neighbors: impl FnOnce(usize, usize) -> (f64, f64),
) -> f64 {
  let position = (count - 1) as f64 * probability;
  let lower = position.floor() as usize;
  let upper = position.ceil() as usize;
  let fraction = position - lower as f64;
  let (start, end) = neighbors(lower, upper);

  // Preserve plateaus exactly: multiplying equal values by complementary weights can
  // round two quantiles in opposite directions on saturated logistic trends.
  if start == end || fraction == 0.0 {
    return start;
  }
  if fraction == 1.0 {
    return end;
  }

  // The difference avoids cancellation for nearby values, but may overflow when
  // the finite endpoints have opposite signs. In that case use bounded weights.
  let difference = end - start;
  if difference.is_finite() {
    start + difference * fraction
  } else {
    start * (1.0 - fraction) + end * fraction
  }
}
