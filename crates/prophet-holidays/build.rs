use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::{env, fs, path::PathBuf};

use serde_json::Value;

fn main() {
  println!("cargo:rerun-if-changed=calendars/manifest.json");

  let manifest: Value = serde_json::from_str(include_str!("calendars/manifest.json"))
    .expect("failed to parse calendar manifest");
  let countries = manifest["countries"]
    .as_object()
    .expect("missing countries");
  let aliases = manifest["aliases"].as_object().expect("missing aliases");

  let mut source = String::new();
  let mut codes = BTreeMap::new();
  for (index, code) in countries.keys().enumerate() {
    writeln!(
      source,
      "const CALENDAR_{index}: &str = include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/calendars/countries/{code}.json\"));"
    )
    .unwrap();
    codes.insert(code.as_str(), index);
  }
  for (alias, country) in aliases {
    let index = codes[country.as_str().expect("invalid alias target")];
    assert!(
      codes.insert(alias, index).is_none(),
      "duplicate code {alias}"
    );
  }

  source.push_str("static COUNTRIES: &[(&str, &str)] = &[\n");
  for (code, index) in codes {
    writeln!(source, "  ({code:?}, CALENDAR_{index}),").unwrap();
  }
  source.push_str("];\n");

  let output = PathBuf::from(env::var_os("OUT_DIR").expect("missing OUT_DIR"));
  fs::write(output.join("catalog.rs"), source).expect("failed to write calendar catalog");
}
