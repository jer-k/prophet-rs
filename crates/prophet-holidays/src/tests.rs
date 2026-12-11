use std::fs;
use std::path::Path;

use serde_json::Value;

use super::*;

const JAN_1_1995: i64 = 788_918_400_000;
const JAN_1_2024: i64 = 1_704_067_200_000;
const JAN_1_2060: i64 = 2_840_140_800_000;
const JAN_1_2061: i64 = 2_871_763_200_000;

#[test]
fn catalog_matches_every_country_file() {
  let manifest: Value = serde_json::from_str(include_str!("../calendars/manifest.json")).unwrap();
  let countries = manifest["countries"].as_object().unwrap();
  let aliases = manifest["aliases"].as_object().unwrap();
  let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("calendars/countries");
  let files = fs::read_dir(directory)
    .unwrap()
    .map(|entry| entry.unwrap().file_name().into_string().unwrap())
    .collect::<BTreeSet<_>>();
  let expected_files = countries
    .keys()
    .map(|code| format!("{code}.json"))
    .collect();
  assert_eq!(files, expected_files);

  let codes = supported_country_codes().collect::<Vec<_>>();
  let expected = countries
    .keys()
    .chain(aliases.keys())
    .map(String::as_str)
    .collect::<BTreeSet<_>>();
  assert_eq!(codes, expected.into_iter().collect::<Vec<_>>());

  for code in countries.keys() {
    let index = codes.binary_search(&code.as_str()).unwrap();
    let calendar: Calendar =
      serde_json::from_str(COUNTRIES[index].1).unwrap_or_else(|err| panic!("{code}: {err}"));
    assert_eq!(calendar.first_year, FIRST_YEAR, "{code}");
    assert_eq!(calendar.years.len(), 66, "{code}");
    assert!(
      calendar.names.windows(2).all(|pair| pair[0] < pair[1]),
      "{code}"
    );
    assert!(
      calendar
        .years
        .iter()
        .flatten()
        .all(|&(day, name)| name < calendar.names.len() && day.checked_mul(DAY_MS).is_some()),
      "{code}"
    );
  }
  for (alias, code) in aliases {
    let index = codes.binary_search(&alias.as_str()).unwrap();
    let canonical = codes.binary_search(&code.as_str().unwrap()).unwrap();
    assert_eq!(COUNTRIES[index].1, COUNTRIES[canonical].1, "{alias}");
  }
}

#[test]
fn aliases_resolve_through_the_public_api() {
  for (alias, country) in [("UK", "GB"), ("TU", "TR"), ("USA", "US")] {
    let calendar = country_holidays(country, &[JAN_1_2024]).unwrap();
    assert!(!calendar.is_empty(), "{country}");
    assert_eq!(country_holidays(alias, &[JAN_1_2024]).unwrap(), calendar);
  }
}

#[test]
fn reports_an_unknown_or_incorrectly_cased_code() {
  for code in ["ZZ", "us"] {
    let error = country_holidays(code, &[JAN_1_2024]).unwrap_err();
    assert_eq!(error, Error::UnknownCountry(code.to_owned()));
    assert!(error.to_string().contains(code));
  }
}

#[test]
fn reports_empty_history() {
  assert_eq!(country_holidays("US", &[]), Err(Error::EmptyHistory));
}

#[test]
fn reports_out_of_range_years_and_accepts_both_endpoints() {
  for (timestamp, year) in [
    (-1, 1969),
    (JAN_1_1995 - 1, 1994),
    (JAN_1_2061, 2061),
    (i64::MIN, -292_275_055),
    (i64::MAX, 292_278_994),
  ] {
    let error = country_holidays("US", &[JAN_1_2024, timestamp]).unwrap_err();
    assert_eq!(error, Error::UnsupportedYear(year));
    assert!(error.to_string().contains(&year.to_string()));
  }
  assert!(
    !country_holidays("US", &[JAN_1_1995, JAN_1_2061 - 1])
      .unwrap()
      .is_empty()
  );
}

#[test]
fn returns_available_dates_in_years_with_known_gaps() {
  let holidays = country_holidays("IN", &[JAN_1_2060]).unwrap();
  assert!(
    holidays
      .iter()
      .any(|holiday| holiday.name == "Republic Day")
  );
  assert!(
    holidays
      .iter()
      .all(|holiday| !holiday.name.contains("Diwali"))
  );
}

#[test]
fn duplicate_or_reordered_history_years_give_the_same_sorted_dates() {
  let holidays = country_holidays("US", &[JAN_1_2024, JAN_1_1995]).unwrap();
  assert_eq!(
    country_holidays("US", &[JAN_1_1995, JAN_1_2024 + 1, JAN_1_2024]).unwrap(),
    holidays
  );
  let new_year = holidays
    .iter()
    .find(|holiday| holiday.name == "New Year's Day")
    .unwrap();
  assert_eq!(new_year.dates.len(), 66);
  assert_eq!(new_year.dates.first(), Some(&JAN_1_1995));
  assert_eq!(new_year.dates.last(), Some(&JAN_1_2060));
  assert!(new_year.dates.windows(2).all(|pair| pair[0] < pair[1]));
}
