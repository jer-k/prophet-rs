#![doc = include_str!("../README.md")]
//!
//! As in Python, a country holiday affects forecasts only under a name selected at fit time.
//! Many lunar holidays are renamed once their dates are estimates, usually from
//! 2027: `Eid al-Fitr` becomes `Eid al-Fitr (estimated)`. A model's history must
//! represent a calendar year that contains the new name for the helper to select it.
//!
//! Use the timestamps of the rows that participate in the fit. This crate
//! selects country holiday names from the history years. Python can also retain
//! a name through a custom holiday and later add country dates for that name.
//!
//! ```
//! use prophet_core::prophet::{Prophet, Rows};
//! use prophet_holidays::country_holidays;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let history = [1_704_067_200_000, 1_704_153_600_000, 1_704_240_000_000];
//! let holidays = country_holidays("US", &history)?;
//! let rows = Rows::new(&history);
//! let values = [15.0, 10.0, 11.0];
//! let mut config = Prophet::default();
//! config.holidays = holidays;
//! let model = config.fit(&rows, &values)?;
//! let forecast = model.predict(&Rows::new(&[1_735_689_600_000]))?;
//! assert_eq!(forecast.yhat.len(), 1);
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeSet;
use std::fmt;

use prophet_core::prophet::Holiday;
use serde::Deserialize;

include!(concat!(env!("OUT_DIR"), "/catalog.rs"));

const DAY_MS: i64 = 86_400_000;
const FIRST_YEAR: i64 = 1995;
const LAST_YEAR: i64 = 2060;

/// Why a country calendar could not be selected.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
  UnknownCountry(String),
  EmptyHistory,
  UnsupportedYear(i64),
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::UnknownCountry(code) => write!(f, "unsupported holiday country code {code:?}"),
      Self::EmptyHistory => f.write_str("country holidays require at least one history timestamp"),
      Self::UnsupportedYear(year) => write!(
        f,
        "history year {year} is outside the country holiday snapshot ({FIRST_YEAR}–{LAST_YEAR})"
      ),
    }
  }
}

impl std::error::Error for Error {}

/// List the supported country codes and aliases in lexicographic order.
pub fn supported_country_codes() -> impl ExactSizeIterator<Item = &'static str> + Clone {
  COUNTRIES.iter().map(|&(code, _)| code)
}

/// Return holidays named in the represented history years, with each name's
/// dates from the entire snapshot. Dates are at midnight, windows are zero, and
/// prior scales use the model default. Holidays and their dates are sorted.
///
/// Country codes are case-sensitive. History timestamps are epoch milliseconds
/// read as timezone-free times. Empty history and years outside the snapshot
/// return an error. In-range years with missing data use what's available.
///
/// For cross-validation, call this with the full usable history. Each fold selects
/// country names again using only its training years, and keeps all custom holidays.
pub fn country_holidays(country: &str, history: &[i64]) -> Result<Vec<Holiday>, Error> {
  let index = COUNTRIES
    .binary_search_by_key(&country, |&(code, _)| code)
    .map_err(|_| Error::UnknownCountry(country.to_owned()))?;
  if history.is_empty() {
    return Err(Error::EmptyHistory);
  }

  let mut years = BTreeSet::new();
  for &timestamp in history {
    let year = civil_year(timestamp);
    if !(FIRST_YEAR..=LAST_YEAR).contains(&year) {
      return Err(Error::UnsupportedYear(year));
    }
    years.insert(year);
  }

  let calendar: Calendar =
    serde_json::from_str(COUNTRIES[index].1).expect("invalid bundled holiday calendar");
  let mut dates: Vec<Option<Vec<i64>>> = vec![None; calendar.names.len()];
  for year in years {
    for &(_, name) in &calendar.years[(year - calendar.first_year) as usize] {
      dates[name].get_or_insert_default();
    }
  }
  let mut calendar_years = vec![Vec::new(); calendar.names.len()];
  for (index, occurrences) in calendar.years.iter().enumerate() {
    let year = calendar.first_year + index as i64;
    for &(day, name) in occurrences {
      if let Some(dates) = &mut dates[name] {
        dates.push(day * DAY_MS);
        if calendar_years[name].last() != Some(&year) {
          calendar_years[name].push(year);
        }
      }
    }
  }

  Ok(
    calendar
      .names
      .into_iter()
      .zip(dates)
      .zip(calendar_years)
      .filter_map(|((name, dates), years)| {
        let mut dates = dates?;
        dates.sort_unstable();
        dates.dedup();
        Some(Holiday::from_country_calendar(name, dates, years))
      })
      .collect(),
  )
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Calendar {
  first_year: i64,
  names: Vec<String>,
  years: Vec<Vec<(i64, usize)>>,
}

fn civil_year(timestamp: i64) -> i64 {
  // Count from January 1 of year 0, then split into Gregorian 400-year cycles.
  let day = timestamp.div_euclid(DAY_MS) + 719_528;
  let cycle = day.div_euclid(146_097);
  let day_in_cycle = day.rem_euclid(146_097);
  let year = day_in_cycle / 365;
  let first_day = year * 365 + (year + 3) / 4 - (year + 99) / 100 + (year + 399) / 400;

  cycle * 400 + year - i64::from(first_day > day_in_cycle)
}

#[cfg(test)]
mod tests;
