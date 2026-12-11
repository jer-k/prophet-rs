use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

struct TestDirectory(PathBuf);

impl TestDirectory {
  fn new(name: &str) -> Self {
    let path = std::env::temp_dir().join(format!("prophet-rs-{name}-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    Self(path)
  }
}

impl Drop for TestDirectory {
  fn drop(&mut self) {
    let _ = fs::remove_dir_all(&self.0);
  }
}

#[test]
fn crashed_worker_reports_an_unknown_stage() {
  let directory = TestDirectory::new("crash");
  fs::write(directory.0.join("cases.json"), r#"[{"id":"broken"}]"#).unwrap();

  let output = Command::new(env!("CARGO_BIN_EXE_prophet-rs-benchmark"))
    .arg("--differential")
    .env("DIFFERENTIAL_RUN_DIRECTORY", &directory.0)
    .output()
    .unwrap();

  assert!(output.status.success());
  let recorded = fs::read_to_string(directory.0.join("prophet-rs.jsonl")).unwrap();
  let outcome: Value = serde_json::from_str(&recorded).unwrap();
  assert_eq!(outcome["caseId"], "broken");
  assert_eq!(outcome["error"], "WorkerFailure");
  assert_eq!(outcome["stage"], "unknown");
}

#[test]
fn fresh_worker_reads_a_large_case_from_its_file() {
  let directory = TestDirectory::new("large-case");
  let path = directory.0.join("case.json");
  let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
  let cases: Vec<Value> = serde_json::from_str(
    &fs::read_to_string(root.join("cases/growth/linear/public-api.json")).unwrap(),
  )
  .unwrap();
  let mut case = cases
    .into_iter()
    .find(|case| case["id"] == "map-explicit-break-small")
    .unwrap();
  case["unusedPadding"] = Value::String("x".repeat(148_000));
  fs::write(&path, serde_json::to_vec(&case).unwrap()).unwrap();

  let output = Command::new(env!("CARGO_BIN_EXE_prophet-rs-benchmark"))
    .arg("--cold")
    .arg(&path)
    .env("BENCHMARK_DATA_ROOT", root.join("inputs"))
    .output()
    .unwrap();

  assert!(
    output.status.success(),
    "{}",
    String::from_utf8_lossy(&output.stderr)
  );
}
