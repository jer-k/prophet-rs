//! Gregorian calendar arithmetic for timezone-free epoch millisecond timestamps.

pub(crate) const DAY_MS: i64 = 86_400_000;

const MONTH_STARTS: [i64; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const DAYS_PER_CYCLE: i64 = 146_097;
const EPOCH_DAY: i64 = 719_528; // Days from January 1, year 0 to January 1, 1970.

/// A Gregorian month, counted from January of year 0.
#[derive(Clone, Copy)]
pub(crate) struct Month(i64);

impl Month {
  pub(crate) fn from_timestamp(timestamp: i64) -> (Self, i64) {
    let (year, day_in_year) = year_and_day(timestamp);
    let month = (0..12)
      .rfind(|&month| month_start(year, month) <= day_in_year)
      .unwrap_or(0);
    let day_in_month = day_in_year - month_start(year, month) + 1;

    (Self(year * 12 + month as i64), day_in_month)
  }

  pub(crate) fn months_since(self, earlier: Self) -> i64 {
    self.0 - earlier.0
  }

  pub(crate) fn advance(self, months: i64) -> Option<Self> {
    self.0.checked_add(months).map(Self)
  }

  pub(crate) fn days(self) -> i64 {
    let (year, month) = self.year_and_month();

    month_start(year, month + 1) - month_start(year, month)
  }

  pub(crate) fn timestamp(self, day: i64, time_of_day: i64) -> Option<i64> {
    let (year, month) = self.year_and_month();
    let epoch_days =
      days_before_year(year) + i128::from(month_start(year, month) + day - 1 - EPOCH_DAY);

    i64::try_from(epoch_days * i128::from(DAY_MS) + i128::from(time_of_day)).ok()
  }

  fn year_and_month(self) -> (i64, usize) {
    (self.0.div_euclid(12), self.0.rem_euclid(12) as usize)
  }
}

pub(crate) fn year(timestamp: i64) -> i64 {
  year_and_day(timestamp).0
}

fn year_and_day(timestamp: i64) -> (i64, i64) {
  let day = timestamp.div_euclid(DAY_MS) + EPOCH_DAY;
  let cycle_year = day.div_euclid(DAYS_PER_CYCLE) * 400;
  let day_in_cycle = day.rem_euclid(DAYS_PER_CYCLE);
  let mut year_in_cycle = day_in_cycle / 365;

  // Ignoring leap days can overestimate the year by at most one within a cycle.
  if days_before_year(year_in_cycle) > i128::from(day_in_cycle) {
    year_in_cycle -= 1;
  }

  let day_in_year = day_in_cycle - days_before_year(year_in_cycle) as i64;

  (cycle_year + year_in_cycle, day_in_year)
}

fn days_before_year(year: i64) -> i128 {
  let year = i128::from(year);

  year * 365 + (year + 3).div_euclid(4) - (year + 99).div_euclid(100) + (year + 399).div_euclid(400)
}

fn month_start(year: i64, month: usize) -> i64 {
  let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);

  MONTH_STARTS[month] + i64::from(leap && month >= 2)
}
