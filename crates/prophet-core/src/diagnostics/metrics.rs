use super::{CrossValidationRow, Error};
use crate::calendar::Month;

/// How to measure the distance from a cutoff to a forecast.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum HorizonUnit {
  #[default]
  Elapsed,
  CalendarMonths,
}

/// The scores at a horizon, or at the right edge of a rolling window.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct PerformanceMetrics {
  /// Elapsed milliseconds or the difference in calendar month numbers, according to the unit.
  pub horizon: i64,
  #[cfg_attr(feature = "serde", serde(with = "crate::serde_float"))]
  pub mse: f64,
  #[cfg_attr(feature = "serde", serde(with = "crate::serde_float"))]
  pub rmse: f64,
  #[cfg_attr(feature = "serde", serde(with = "crate::serde_float"))]
  pub mae: f64,
  /// Absent if any actual in the input has magnitude less than `1e-8`.
  #[cfg_attr(
    feature = "serde",
    serde(default, with = "crate::serde_float::optional")
  )]
  pub mape: Option<f64>,
  /// Zero actuals contribute infinity when the prediction is nonzero, and NaN when it is zero.
  /// A window containing a NaN contribution has NaN MDAPE, as in Python Prophet.
  /// With Serde, non-finite metrics are strings such as `"NaN"` and `"Infinity"` in JSON.
  #[cfg_attr(feature = "serde", serde(with = "crate::serde_float"))]
  pub mdape: f64,
  #[cfg_attr(feature = "serde", serde(with = "crate::serde_float"))]
  pub smape: f64,
  /// Absent if any input row lacks prediction bounds.
  pub coverage: Option<f64>,
}

/// Score historical forecasts, keeping input order among equal horizons.
/// Python Prophet uses an unstable sort, so MDAPE can differ if the window splits a tied group.
///
/// A negative window scores each row, zero scores each distinct horizon, and one
/// scores all rows. Intermediate fractions set the minimum number of rows per
/// rolling window, rounded down with a minimum of one.
///
/// Actuals and point forecasts must be finite. Elapsed horizons must fit in an `i64`.
pub fn performance_metrics(
  rows: &[CrossValidationRow],
  rolling_window: f64,
  unit: HorizonUnit,
) -> Result<Vec<PerformanceMetrics>, Error> {
  if !rolling_window.is_finite() {
    return Err(Error::InvalidRollingWindow);
  }
  if rows.is_empty() {
    return Ok(Vec::new());
  }

  let mut entries = Vec::with_capacity(rows.len());
  for (index, row) in rows.iter().enumerate() {
    let horizon = match unit {
      HorizonUnit::Elapsed => row
        .timestamp
        .checked_sub(row.cutoff)
        .ok_or(Error::HorizonOverflow { row: index })?,
      HorizonUnit::CalendarMonths => {
        let (month, _) = Month::from_timestamp(row.timestamp);
        let (cutoff, _) = Month::from_timestamp(row.cutoff);

        month.months_since(cutoff)
      }
    };
    if !row.actual.is_finite() || !row.yhat.is_finite() {
      return Err(Error::InvalidMetricRow { row: index });
    }

    entries.push((horizon, row));
  }
  entries.sort_by_key(|&(horizon, _)| horizon);

  let has_mape = rows.iter().all(|row| row.actual.abs() >= 1e-8);
  let has_coverage = rows.iter().all(|row| row.interval.is_some());
  let scores = entries
    .iter()
    .map(|&(_, row)| Score::new(row, has_mape, has_coverage));
  if rolling_window < 0.0 {
    return Ok(
      entries
        .iter()
        .zip(scores)
        .map(|(&(horizon, _), score)| score.at_horizon(horizon, has_mape, has_coverage))
        .collect(),
    );
  }

  let scores: Vec<_> = scores.collect();
  let window = ((rolling_window * rows.len() as f64) as usize).clamp(1, rows.len());
  let mut groups = Vec::new();
  let mut start = 0;
  for group in entries.chunk_by(|left, right| left.0 == right.0) {
    let end = start + group.len();
    let mut sums = [GroupSum::default(); MEAN_COUNT];
    for score in &scores[start..end] {
      for (sum, value) in sums.iter_mut().zip(score.means) {
        sum.add(value);
      }
    }
    groups.push(Group {
      horizon: group[0].0,
      start,
      end,
      sums: sums.map(|sum| sum.total),
    });
    start = end;
  }

  let mut results = rolling_means(&groups, window, has_mape, has_coverage);
  let mut medians = SlidingMedian::new(&scores);
  let first = groups.len() - results.len();
  for (result, group) in results.iter_mut().zip(&groups[first..]) {
    let start = group.start.min(group.end - window);
    result.mdape = medians.get(&scores, start, group.end);
  }

  Ok(results)
}

// MSE, MAE, MAPE, SMAPE and coverage. RMSE follows from MSE, and MDAPE has its own window.
const MEAN_COUNT: usize = 5;

struct Score {
  means: [f64; MEAN_COUNT],
  mdape: f64,
}

impl Score {
  fn new(row: &CrossValidationRow, has_mape: bool, has_coverage: bool) -> Self {
    let error = row.actual - row.yhat;
    let ae = error.abs();
    let ape = (error / row.actual).abs();
    let smape = ae / ((row.actual.abs() + row.yhat.abs()) / 2.0);
    let covered = has_coverage
      && row
        .interval
        .is_some_and(|(lower, upper)| lower <= row.actual && row.actual <= upper);

    Self {
      means: [
        error * error,
        ae,
        if has_mape { ape } else { 0.0 },
        if smape.is_nan() { 0.0 } else { smape },
        f64::from(u8::from(covered)),
      ],
      mdape: ape,
    }
  }

  fn at_horizon(self, horizon: i64, has_mape: bool, has_coverage: bool) -> PerformanceMetrics {
    let [mse, mae, mape, smape, coverage] = self.means;
    // Subtracting neighboring group sums can make a zero mean slightly negative.
    let mse = if mse < 0.0 { 0.0 } else { mse };

    PerformanceMetrics {
      horizon,
      mse,
      rmse: mse.sqrt(),
      mae,
      mape: has_mape.then_some(mape),
      mdape: self.mdape,
      smape,
      coverage: has_coverage.then_some(coverage),
    }
  }
}

struct Group {
  horizon: i64,
  start: usize,
  end: usize,
  sums: [f64; MEAN_COUNT],
}

impl Group {
  fn len(&self) -> usize {
    self.end - self.start
  }
}

/// pandas group sums use Kahan compensation in row order.
#[derive(Clone, Copy, Default)]
struct GroupSum {
  total: f64,
  compensation: f64,
}

impl GroupSum {
  fn add(&mut self, value: f64) {
    let corrected = value - self.compensation;
    let next = self.total + corrected;

    self.compensation = (next - self.total) - corrected;
    if self.compensation.is_nan() {
      self.compensation = 0.0;
    }
    self.total = next;
  }
}

fn rolling_means(
  groups: &[Group],
  window: usize,
  has_mape: bool,
  has_coverage: bool,
) -> Vec<PerformanceMetrics> {
  let mut results = Vec::new();
  let mut trailing = groups.len();
  let mut count = 0;
  let mut total = [0.0; MEAN_COUNT];

  // Prophet walks backward, taking a proportional share of the oldest group.
  for group in groups.iter().rev() {
    count += group.len();
    for (total, sum) in total.iter_mut().zip(group.sums) {
      *total += sum;
    }

    while count >= window {
      trailing -= 1;
      let newest = &groups[trailing];
      let means = std::array::from_fn(|index| {
        let excess = ((count - window) as f64 * group.sums[index]) / group.len() as f64;

        (total[index] - excess) / window as f64
      });
      results.push(Score { means, mdape: 0.0 }.at_horizon(newest.horizon, has_mape, has_coverage));

      count -= newest.len();
      for (total, sum) in total.iter_mut().zip(newest.sums) {
        *total -= sum;
      }
    }
  }

  results.reverse();

  results
}

/// Count values by rank in a Fenwick tree so overlapping median windows can share work.
struct SlidingMedian {
  values: Vec<f64>,
  counts: Vec<usize>,
  nan_count: usize,
  start: usize,
  end: usize,
}

impl SlidingMedian {
  fn new(scores: &[Score]) -> Self {
    let mut values: Vec<_> = scores
      .iter()
      .map(|score| score.mdape)
      .filter(|x| !x.is_nan())
      .collect();
    values.sort_unstable_by(f64::total_cmp);
    values.dedup();

    Self {
      counts: vec![0; values.len() + 1],
      values,
      nan_count: 0,
      start: 0,
      end: 0,
    }
  }

  fn get(&mut self, scores: &[Score], start: usize, end: usize) -> f64 {
    for score in &scores[self.end..end] {
      self.adjust(score.mdape, true);
    }
    for score in &scores[self.start..start] {
      self.adjust(score.mdape, false);
    }
    self.start = start;
    self.end = end;

    if self.nan_count > 0 {
      return f64::NAN;
    }

    let len = end - start;
    let upper = self.at_rank(len / 2 + 1);
    if len % 2 == 1 {
      return upper;
    }

    // NumPy averages the two middle values in this order.
    (self.at_rank(len / 2) + upper) / 2.0
  }

  fn adjust(&mut self, value: f64, add: bool) {
    if value.is_nan() {
      if add {
        self.nan_count += 1;
      } else {
        self.nan_count -= 1;
      }

      return;
    }

    let mut index = self.values.partition_point(|x| *x < value) + 1;
    while index < self.counts.len() {
      if add {
        self.counts[index] += 1;
      } else {
        self.counts[index] -= 1;
      }
      index += index & index.wrapping_neg();
    }
  }

  fn at_rank(&self, mut rank: usize) -> f64 {
    let mut index = 0;
    let mut bit = 1 << self.counts.len().ilog2();

    while bit > 0 {
      let next = index + bit;
      if next < self.counts.len() && self.counts[next] < rank {
        rank -= self.counts[next];
        index = next;
      }
      bit >>= 1;
    }

    self.values[index]
  }
}
