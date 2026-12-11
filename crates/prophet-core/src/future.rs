//! Forecast timestamps that extend the latest date in a history.

use std::alloc::Layout;
use std::fmt;

use crate::calendar::{DAY_MS, Month};

/// The frequency of future timestamps.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum Frequency {
  Hourly,
  #[default]
  Daily,
  Weekly(Weekday),
  MonthStart,
  MonthEnd,
}

/// The day on which a weekly schedule lands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Weekday {
  Sunday,
  Monday,
  Tuesday,
  Wednesday,
  Thursday,
  Friday,
  Saturday,
}

/// Why a future schedule could not be generated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
  EmptyHistory,
  TimestampOverflow,
  AllocationFailed,
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(match self {
      Self::EmptyHistory => "future timestamps require at least one historical timestamp",
      Self::TimestampOverflow => "future timestamp is outside the epoch millisecond range",
      Self::AllocationFailed => "could not allocate the future timestamps",
    })
  }
}

impl std::error::Error for Error {}

/// Generate the next `periods` timestamps after the latest date in `history`.
///
/// Weekly and monthly schedules keep the latest date's time of day.
pub fn future_timestamps(
  history: &[i64],
  periods: usize,
  frequency: Frequency,
) -> Result<Vec<i64>, Error> {
  let &anchor = history.iter().max().ok_or(Error::EmptyHistory)?;
  if periods == 0 {
    return Ok(Vec::new());
  }

  Layout::array::<i64>(periods).map_err(|_| Error::AllocationFailed)?;

  let schedule = Schedule::after(anchor, frequency);
  schedule
    .timestamp(periods - 1)
    .ok_or(Error::TimestampOverflow)?;

  let mut result = Vec::new();
  result
    .try_reserve_exact(periods)
    .map_err(|_| Error::AllocationFailed)?;
  for index in 0..periods {
    result.push(schedule.timestamp(index).ok_or(Error::TimestampOverflow)?);
  }

  Ok(result)
}

enum Schedule {
  Fixed {
    first: i128,
    step: i128,
  },
  Monthly {
    month: Month,
    first: i64,
    time_of_day: i64,
    end: bool,
  },
}

impl Schedule {
  fn after(anchor: i64, frequency: Frequency) -> Self {
    match frequency {
      Frequency::Hourly | Frequency::Daily => {
        let step = i128::from(if frequency == Frequency::Hourly {
          3_600_000
        } else {
          DAY_MS
        });

        Self::Fixed {
          first: i128::from(anchor) + step,
          step,
        }
      }
      Frequency::Weekly(weekday) => {
        // January 1, 1970 was Thursday (4 with Sunday as 0).
        let anchor_weekday = (anchor.div_euclid(DAY_MS) + 4).rem_euclid(7);
        let days = (weekday as i64 - anchor_weekday - 1).rem_euclid(7) + 1;

        Self::Fixed {
          first: i128::from(anchor) + i128::from(days * DAY_MS),
          step: i128::from(7 * DAY_MS),
        }
      }
      Frequency::MonthStart | Frequency::MonthEnd => {
        let (month, day) = Month::from_timestamp(anchor);
        let end = frequency == Frequency::MonthEnd;

        Self::Monthly {
          month,
          first: i64::from(!end || day == month.days()),
          time_of_day: anchor.rem_euclid(DAY_MS),
          end,
        }
      }
    }
  }

  fn timestamp(&self, index: usize) -> Option<i64> {
    match *self {
      Self::Fixed { first, step } => i64::try_from(first + step * index as i128).ok(),
      Self::Monthly {
        month,
        first,
        time_of_day,
        end,
      } => {
        let month = month.advance(i64::try_from(index).ok()?.checked_add(first)?)?;
        let day = if end { month.days() } else { 1 };

        month.timestamp(day, time_of_day)
      }
    }
  }
}

#[cfg(test)]
mod tests;
