use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{SecondsFormat, Utc};
use prophet_core::prophet::{Error as ProphetError, FittedProphet};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};
use wait_timeout::ChildExt;

mod evaluation;
mod input;
mod projection;

use input::{Case, Dataset, Input, Kind, Workload};
use projection::SavedModel;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const IMPLEMENTATION: &str = "prophet-rs";
const PROTOCOL: &str = "PROPHET_RS_BENCHMARK_RESULT=";
const MAX_WORKER_BYTES: u64 = 64 * 1_048_576;

fn env_path(name: &str, fallback: &str) -> PathBuf {
  env::var_os(name).map_or_else(|| PathBuf::from(fallback), PathBuf::from)
}

fn ensure(condition: bool, message: &str) -> Result<()> {
  if condition {
    Ok(())
  } else {
    Err(message.into())
  }
}

#[derive(Debug)]
enum WorkerError {
  Timeout,
  Failed(String),
}

// Linux reparents abandoned descendants to the coordinator so it can reap the full case group.
#[cfg(target_os = "linux")]
fn adopt_orphans() -> io::Result<()> {
  let enabled: libc::c_ulong = 1;
  let unused: libc::c_ulong = 0;
  // SAFETY: prctl takes the child-subreaper option followed by four unsigned long arguments.
  let status = unsafe {
    libc::prctl(
      libc::PR_SET_CHILD_SUBREAPER,
      enabled,
      unused,
      unused,
      unused,
    )
  };
  if status == -1 {
    return Err(io::Error::last_os_error());
  }
  Ok(())
}

#[cfg(not(target_os = "linux"))]
fn adopt_orphans() -> io::Result<()> {
  Ok(())
}

#[derive(Clone, Copy)]
enum WorkerScope {
  Case,
  Nested,
}

fn finish_worker(process: &mut Child, scope: WorkerScope) -> io::Result<()> {
  if matches!(scope, WorkerScope::Nested) {
    let _ = process.kill();
    process.wait()?;
    return Ok(());
  }

  let group = process.id() as libc::pid_t;
  // SAFETY: the worker was started as leader of its own process group.
  let killed = unsafe { libc::killpg(group, libc::SIGKILL) };
  if killed == -1 {
    let error = io::Error::last_os_error();
    if error.raw_os_error() != Some(libc::ESRCH) {
      return Err(error);
    }
  }
  process.wait()?;

  loop {
    // SAFETY: a negative process group ID limits the wait to children in that group.
    if unsafe { libc::waitpid(-group, std::ptr::null_mut(), 0) } != -1 {
      continue;
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
      Some(libc::ECHILD) => return Ok(()),
      Some(libc::EINTR) => continue,
      _ => return Err(error),
    }
  }
}

fn wait_for_worker(
  process: &mut Child,
  scope: WorkerScope,
  deadline: Instant,
) -> std::result::Result<ExitStatus, WorkerError> {
  let status = process.wait_timeout(deadline.saturating_duration_since(Instant::now()));
  let timely = Instant::now() < deadline;
  finish_worker(process, scope).map_err(worker_io_error)?;

  match status.map_err(worker_io_error)? {
    Some(status) if timely => Ok(status),
    _ => Err(WorkerError::Timeout),
  }
}

fn worker_io_error(error: io::Error) -> WorkerError {
  WorkerError::Failed(error.to_string())
}

fn child(
  timeout_seconds: u64,
  scope: WorkerScope,
  args: &[&str],
  payload: Option<&[u8]>,
) -> std::result::Result<Value, WorkerError> {
  let deadline = Instant::now()
    .checked_add(Duration::from_secs(timeout_seconds))
    .ok_or_else(|| WorkerError::Failed("worker deadline is out of range".into()))?;
  let mut command = Command::new(env::current_exe().map_err(worker_io_error)?);
  command.args(args);
  run_child(command, deadline, scope, payload)
}

fn run_child(
  mut command: Command,
  deadline: Instant,
  worker_scope: WorkerScope,
  payload: Option<&[u8]>,
) -> std::result::Result<Value, WorkerError> {
  if matches!(worker_scope, WorkerScope::Case) {
    command.process_group(0);
  }
  let mut process = command
    .stdin(if payload.is_some() {
      Stdio::piped()
    } else {
      Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(worker_io_error)?;
  let stdout = process
    .stdout
    .take()
    .ok_or_else(|| WorkerError::Failed("worker stdout unavailable".into()))?;
  let stderr = process
    .stderr
    .take()
    .ok_or_else(|| WorkerError::Failed("worker stderr unavailable".into()))?;
  let stdin = process.stdin.take();

  thread::scope(|scope| {
    let read = |pipe: &mut dyn Read| {
      let mut bytes = Vec::new();
      pipe.take(MAX_WORKER_BYTES + 1).read_to_end(&mut bytes)?;
      Ok::<_, io::Error>(bytes)
    };
    let out = scope.spawn(move || read(&mut { stdout }));
    let err = scope.spawn(move || read(&mut { stderr }));
    let writer = scope.spawn(move || match (stdin, payload) {
      (Some(mut pipe), Some(bytes)) => pipe.write_all(bytes),
      _ => Ok(()),
    });

    let status = wait_for_worker(&mut process, worker_scope, deadline)?;

    let stdout = out
      .join()
      .map_err(|_| WorkerError::Failed("worker output reader panicked".into()))?
      .map_err(worker_io_error)?;
    let stderr = err
      .join()
      .map_err(|_| WorkerError::Failed("worker error reader panicked".into()))?
      .map_err(worker_io_error)?;
    if !status.success() {
      let details: String = String::from_utf8_lossy(&stderr)
        .trim()
        .chars()
        .take(4_000)
        .collect();
      return Err(WorkerError::Failed(if details.is_empty() {
        status.to_string()
      } else {
        format!("{status}: {details}")
      }));
    }
    writer
      .join()
      .map_err(|_| WorkerError::Failed("worker input writer panicked".into()))?
      .map_err(worker_io_error)?;
    if stdout.len() as u64 > MAX_WORKER_BYTES {
      return Err(WorkerError::Failed(
        "worker exceeded the protocol size limit".into(),
      ));
    }
    let output = parse_worker_protocol(&stdout);
    if Instant::now() >= deadline {
      return Err(WorkerError::Timeout);
    }
    output
  })
}

fn parse_worker_protocol(stdout: &[u8]) -> std::result::Result<Value, WorkerError> {
  let stdout = String::from_utf8_lossy(stdout);
  let mut lines = stdout
    .lines()
    .filter_map(|line| line.strip_prefix(PROTOCOL));
  let line = lines
    .next()
    .filter(|_| lines.next().is_none())
    .ok_or_else(|| {
      WorkerError::Failed("worker must emit exactly one result protocol line".into())
    })?;

  serde_json::from_str(line).map_err(|error| WorkerError::Failed(error.to_string()))
}

fn fresh(case: &Case, case_path: &str, mode: &str, payload: Option<&[u8]>) -> Result<Value> {
  let output = child(
    case.timeout_seconds,
    WorkerScope::Nested,
    &[mode, case_path],
    payload,
  )
  .map_err(|error| match error {
    WorkerError::Timeout => format!("{mode} worker exceeded {} seconds", case.timeout_seconds),
    WorkerError::Failed(error) => format!("{mode} worker failed: {error}"),
  })?;

  // Verification modes return projections that their callers decode and compare.
  if !mode.starts_with("--verify-") {
    require_worker_acknowledgement(&output)?;
  }

  Ok(output)
}

fn require_worker_acknowledgement(output: &Value) -> Result<()> {
  ensure(
    output.as_object().is_some_and(|fields| {
      fields.len() == 1 && fields.get("status").and_then(Value::as_str) == Some("passed")
    }),
    "fresh worker did not acknowledge success",
  )
}

fn measure<T>(case: &Case, mut operation: impl FnMut() -> Result<T>) -> Result<Vec<u128>> {
  for _ in 0..case.warmup_iterations {
    black_box(operation()?);
  }
  samples(case, operation)
}

fn samples<T>(case: &Case, mut operation: impl FnMut() -> Result<T>) -> Result<Vec<u128>> {
  (0..case.measured_iterations)
    .map(|_| {
      let start = Instant::now();
      let value = operation()?;
      let elapsed = start.elapsed().as_nanos();
      black_box(value);
      Ok(elapsed)
    })
    .collect()
}

fn measurement(
  case: &Case,
  case_path: &str,
  dataset: &Dataset,
  run: usize,
  phase: &str,
) -> Result<Value> {
  let comparison = if case.workload.uncertainty.is_some() && case.workload.mcmc.is_none() {
    "scalar-process-different-public-work"
  } else {
    &case.workload.comparison.kind
  };
  let times = if case.workload.kind == Kind::Evaluation {
    match phase {
      "evaluation-input-conversion" => measure(case, || dataset.history())?,
      "evaluation-plan" => measure(case, || evaluation::plan(case, &dataset.history()?.columns))?,
      "evaluation-point" => measure(case, || {
        evaluation::evaluate(case, &dataset.history()?, false)
      })?,
      "evaluation-intervals" => measure(case, || {
        evaluation::evaluate(case, &dataset.history()?, true)
      })?,
      "evaluation-metrics" | "evaluation-metrics-monthly" => {
        let rows = evaluation::evaluate(case, &dataset.history()?, false)?;
        measure(case, || {
          evaluation::metrics(&rows, &case.workload, phase == "evaluation-metrics-monthly")
        })?
      }
      "cold-first-evaluation" => {
        samples(case, || fresh(case, case_path, "--cold-evaluation", None))?
      }
      _ => return Err(format!("unsupported evaluation phase {phase}").into()),
    }
  } else {
    let input = Input::new(dataset)?;
    let model = input.fit(&case.workload)?;
    black_box(model.predict(&input.future.rows())?);
    let encoded = serde_json::to_vec(&model)?;
    let fit_predict = |input: &Input| -> Result<_> {
      Ok(input.fit(&case.workload)?.predict(&input.future.rows())?)
    };
    match phase {
      "adapter-input-conversion" | "uncertainty-input-conversion" => {
        measure(case, || Input::new(dataset))?
      }
      "warm-fit" => measure(case, || input.fit(&case.workload))?,
      "warm-predict" => measure(case, || Ok(model.predict(&input.future.rows())?))?,
      "warm-fit-predict" => measure(case, || fit_predict(&input))?,
      "warm-fit-predict-with-conversion" => measure(case, || fit_predict(&Input::new(dataset)?))?,
      "cold-first-forecast" => samples(case, || fresh(case, case_path, "--cold", None))?,
      "model-json-encode" => measure(case, || Ok(serde_json::to_vec(&model)?))?,
      "model-json-decode" => measure(case, || {
        Ok(serde_json::from_slice::<FittedProphet>(&encoded)?)
      })?,
      "fresh-process-restored-predict" => samples(case, || {
        fresh(case, case_path, "--restored", Some(&encoded))
      })?,
      "warm-uncertainty" => {
        let controls = case
          .workload
          .uncertainty
          .as_ref()
          .ok_or("missing uncertainty controls")?;
        measure(case, || {
          Ok(model.predict_with_intervals(&input.future.rows(), controls.into())?)
        })?
      }
      "cold-first-uncertainty" => {
        samples(case, || fresh(case, case_path, "--cold-uncertainty", None))?
      }
      "fresh-process-restored-uncertainty" => samples(case, || {
        fresh(case, case_path, "--restored-uncertainty", Some(&encoded))
      })?,
      "warm-anomalies" => measure(case, || {
        projection::anomalies(&input.fit(&case.workload)?, case, &input)
      })?,
      _ => return Err(format!("unsupported benchmark phase {phase}").into()),
    }
  };

  let mut result = json!({
    "caseId": case.id, "implementation": IMPLEMENTATION, "phase": phase, "comparison": comparison,
    "evidenceId": case.workload.comparison.evidence_id, "run": run, "samplesNanoseconds": times,
    "correctness": "locally-passed",
  });
  if (case.workload.kind == Kind::Evaluation
    || phase == "warm-uncertainty"
    || case.calendar_snapshot.is_some())
    && let Some(rss) = proc_status("/proc/self/status", "VmHWM:")
      .and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
  {
    result["peakRssBytes"] = json!(rss * 1_024);
  }
  Ok(result)
}

fn proc_status(path: &str, field: &str) -> Option<String> {
  fs::read_to_string(path)
    .ok()?
    .lines()
    .find_map(|line| line.strip_prefix(field))
    .map(|value| value.trim().to_owned())
}

fn worker(
  case: &Case,
  case_path: &str,
  dataset: &Dataset,
  run: usize,
  stage: &str,
) -> Result<Value> {
  let mut output = json!({ "measurements": [] });
  if stage != "timing" {
    output["correctness"] = if case.workload.kind == Kind::Evaluation {
      evaluation::correctness(case, dataset, run)?
    } else {
      projection::correctness(case, case_path, dataset, run)?
    };
  }
  if stage != "correctness" {
    let measurements = case
      .phases
      .iter()
      .map(|phase| measurement(case, case_path, dataset, run, phase))
      .collect::<Result<Vec<_>>>()?;
    output["measurements"] = json!(measurements);
  }
  Ok(output)
}

fn version(source: &str) -> &str {
  source
    .lines()
    .find_map(|line| line.strip_prefix("version = \""))
    .and_then(|version| version.strip_suffix('"'))
    .unwrap_or("unavailable")
}

fn environment() -> Result<Value> {
  let command = |program, args: &[&str]| {
    Command::new(program)
      .args(args)
      .output()
      .ok()
      .filter(|output| output.status.success())
      .map_or_else(
        || "unavailable".into(),
        |output| String::from_utf8_lossy(&output.stdout).trim().to_owned(),
      )
  };
  let threads: Vec<_> = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    .map(|name| json!({ "name": name, "value": env::var(name).unwrap_or_else(|_| "unset".into()) }))
    .into();
  Ok(json!({
    "runtime": "rust",
    "runtimeVersion": option_env!("BENCHMARK_RUSTC_VERSION").unwrap_or("unavailable"),
    "operatingSystem": command("uname", &["-sr"]),
    "architecture": env::consts::ARCH,
    "processor": proc_status("/proc/cpuinfo", "model name").map(|s| s.trim_start_matches(':').trim().to_owned())
      .unwrap_or_else(|| "unavailable".into()),
    "containerPlatform": env::var("BENCHMARK_CONTAINER_PLATFORM").unwrap_or_else(|_| "unavailable".into()),
    "versions": [
      { "name": "prophet-core", "value": version(include_str!("../../../../../crates/prophet-core/Cargo.toml")) },
      { "name": "prophet-holidays", "value": version(include_str!("../../../../../crates/prophet-holidays/Cargo.toml")) },
      { "name": "rust-build-profile", "value": if cfg!(debug_assertions) { "debug" } else { "release" } }
    ],
    "artifactHashes": [
      { "name": "prophet-rs-benchmark", "value": input::sha256(&fs::read(env::current_exe()?)?) },
      { "name": "Cargo.lock", "value": input::sha256(include_bytes!("../../../../../Cargo.lock")) }
    ],
    "numericalThreads": threads,
    "resources": [
      { "name": "logical-cpu-count", "value": thread::available_parallelism().map_or_else(|_| "unavailable".into(), |count| count.to_string()) },
      { "name": "runtime-total-memory-bytes", "value": proc_status("/proc/meminfo", "MemTotal:").and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
        .map_or_else(|| "unavailable".into(), |size| (size * 1_024).to_string()) },
      { "name": "cgroup-memory-max", "value": fs::read_to_string("/sys/fs/cgroup/memory.max").map_or_else(|_| "unavailable".into(), |value| value.trim().to_owned()) },
      { "name": "collection-method", "value": "Rust std, Linux procfs and cgroup-v2" }
    ],
    "memoryMeasurement": "warm-uncertainty/evaluation/country lifecycle: worker high-water RSS via Linux VmHWM (KiB); includes previous operations and excludes subprocess peaks"
  }))
}

fn coordinate() -> Result<()> {
  adopt_orphans()?;
  let stage = env::var("BENCHMARK_STAGE").unwrap_or_else(|_| "all".into());
  ensure(
    matches!(stage.as_str(), "all" | "correctness" | "timing"),
    "unknown benchmark stage",
  )?;
  let output = env_path(
    "BENCHMARK_OUTPUT_PATH",
    "benchmark/results/runs/prophet-rs.json",
  );
  let mut result = if stage == "timing" {
    serde_json::from_reader(File::open(&output)?)?
  } else {
    json!({ "schemaVersion": 1, "implementation": IMPLEMENTATION, "failures": [], "correctness": [] })
  };
  let eligible: Option<Value> = if stage == "timing" {
    let path =
      env::var_os("BENCHMARK_ELIGIBILITY_PATH").ok_or("timing requires an eligibility path")?;
    Some(serde_json::from_reader(File::open(path)?)?)
  } else {
    None
  };
  let requested = env::var("BENCHMARK_CASE_IDS").unwrap_or_default();
  let mut measurements = Vec::new();

  let case_directory = env_path("BENCHMARK_CASE_DIRECTORY", "/results/case-inputs");
  for (index, declaration) in input::cases()?.into_iter().enumerate() {
    let case: Case = serde_json::from_str(declaration.get())?;
    if !requested.trim().is_empty() && !requested.split(',').any(|id| id.trim() == case.id) {
      continue;
    }
    if let Some(eligible) = &eligible
      && !eligible["caseIds"]
        .as_array()
        .ok_or("invalid eligible case list")?
        .iter()
        .any(|id| id == &case.id)
    {
      continue;
    }

    let case_path = case_directory.join(format!("{index}.json"));
    let case_path = case_path.to_str().ok_or("case path is not UTF-8")?;
    for run in 0..case.independent_runs {
      let output = child(
        case.timeout_seconds,
        WorkerScope::Case,
        &["--worker", case_path, &run.to_string(), &stage],
        None,
      );
      match output {
        Ok(mut output) => {
          measurements.append(
            output["measurements"]
              .as_array_mut()
              .ok_or("invalid worker measurements")?,
          );
          if let Some(correctness) = output
            .as_object_mut()
            .and_then(|value| value.remove("correctness"))
          {
            result["correctness"]
              .as_array_mut()
              .ok_or("invalid correctness list")?
              .push(correctness);
          }
        }
        Err(error) => {
          let (failure_stage, message) = match error {
            WorkerError::Timeout => (
              "timeout",
              format!("Worker exceeded {} seconds", case.timeout_seconds),
            ),
            WorkerError::Failed(message) if stage == "correctness" => ("correctness", message),
            WorkerError::Failed(message) => ("runtime", message),
          };
          result["failures"]
            .as_array_mut()
            .ok_or("invalid failures list")?
            .push(json!({
              "caseId": case.id, "implementation": IMPLEMENTATION, "run": run,
              "stage": failure_stage, "benchmarkStage": stage,
              "message": if message.is_empty() { "Worker failed".into() } else { message },
            }));
        }
      }
    }
  }
  result["generatedAt"] = json!(Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true));
  result["environment"] = environment()?;
  result["measurements"] = json!(measurements);
  let mut file = BufWriter::new(File::create(output)?);
  serde_json::to_writer(&mut file, &result)?;
  writeln!(file)?;
  file.flush()?;
  Ok(())
}

#[derive(Deserialize)]
struct DifferentialCase {
  id: String,
  workload: Workload,
  dataset: Dataset,
}

fn differential_case(case: &DifferentialCase) -> Value {
  let started = Instant::now();
  let seconds = || started.elapsed().as_secs_f64();
  let failure = |stage, error: Box<dyn std::error::Error>| {
    let model_error = error.downcast_ref::<ProphetError>();
    let rejected = match model_error {
      Some(
        ProphetError::Fit(_)
        | ProphetError::Predict(_)
        | ProphetError::Sampling(_)
        | ProphetError::Intervals(_),
      )
      | None => false,
      Some(_) => true,
    };
    let mut outcome = json!({ "caseId": case.id, "status": "failed", "stage": stage,
      "error": if model_error.is_some() { "ProphetError" } else { "WorkerFailure" },
      "message": error.to_string().chars().take(500).collect::<String>(), "seconds": seconds() });
    if rejected {
      outcome["rejected"] = json!(true);
    }
    if let Some(error) = model_error {
      outcome["reason"] = json!(format!("{error:?}"));
    }
    outcome
  };
  let (input, model) = match Input::new(&case.dataset).and_then(|input| {
    let model = input.fit(&case.workload)?;
    Ok((input, model))
  }) {
    Ok(fitted) => fitted,
    Err(error) => return failure("fit", error),
  };
  let forecast = (|| -> Result<_> {
    let saved = SavedModel::new(&model)?;
    let predicted = model.predict(&input.future.rows())?;
    Ok((
      saved.forecasts(&predicted, &input.future.timestamps)?,
      saved.noise_scale,
    ))
  })();
  match forecast {
    Ok((forecasts, noise_scale)) => json!({ "caseId": case.id, "status": "fitted",
      "forecasts": forecasts, "noiseScale": noise_scale, "seconds": seconds() }),
    Err(error) => failure("predict", error),
  }
}

fn differential() -> Result<()> {
  adopt_orphans()?;
  #[derive(Deserialize)]
  struct CaseId<'a> {
    id: &'a str,
  }

  let timeout_seconds = env::var("DIFFERENTIAL_CASE_TIMEOUT_SECONDS")
    .unwrap_or_else(|_| "300".into())
    .parse::<u64>()?;
  ensure(
    timeout_seconds > 0,
    "differential case timeout must be positive",
  )?;

  let root = env_path("DIFFERENTIAL_RUN_DIRECTORY", "/results");
  let cases: Vec<Box<RawValue>> =
    serde_json::from_reader(BufReader::new(File::open(root.join("cases.json"))?))?;
  let mut output = BufWriter::new(File::create(root.join("prophet-rs.jsonl"))?);

  for (index, case) in cases.iter().enumerate() {
    let CaseId { id } = serde_json::from_str(case.get())?;
    let start = Instant::now();
    let outcome = match child(
      timeout_seconds,
      WorkerScope::Case,
      &["--differential-worker"],
      Some(case.get().as_bytes()),
    ) {
      Ok(outcome) => outcome,
      Err(error) => {
        let (kind, message) = match error {
          WorkerError::Timeout => (
            "CaseTimeout",
            format!("Case exceeded {timeout_seconds} seconds"),
          ),
          WorkerError::Failed(message) => ("WorkerFailure", message),
        };
        json!({
          "caseId": id, "status": "failed", "stage": "unknown", "error": kind,
          "message": message.chars().take(500).collect::<String>(),
          "seconds": start.elapsed().as_secs_f64(),
        })
      }
    };

    serde_json::to_writer(&mut output, &outcome)?;
    writeln!(output)?;
    output.flush()?;
    println!(
      "prophet-rs {}/{} {} {} {:.2}s",
      index + 1,
      cases.len(),
      id,
      outcome["status"].as_str().unwrap_or("unknown"),
      outcome["seconds"].as_f64().unwrap_or_default()
    );
  }
  Ok(())
}

fn process_phase(case: &Case, dataset: &Dataset, mode: &str) -> Result<Value> {
  if mode == "--cold-evaluation" {
    black_box(evaluation::evaluate(case, &dataset.history()?, false)?);
    return Ok(json!({ "status": "passed" }));
  }

  let input = Input::new(dataset)?;
  let model = if mode.contains("restored") {
    serde_json::from_reader(BufReader::new(io::stdin().lock()))?
  } else {
    input.fit(&case.workload)?
  };
  let length = input.future.timestamps.len();
  if mode.ends_with("uncertainty") {
    let controls = case
      .workload
      .uncertainty
      .as_ref()
      .ok_or("missing uncertainty controls")?;
    let (_, intervals) = model.predict_with_intervals(&input.future.rows(), controls.into())?;
    if mode.starts_with("--verify") {
      return Ok(json!(projection::interval_projection(&intervals, length)?));
    }
    ensure(
      intervals.yhat_lower.len() == length,
      "uncertainty omitted requested rows",
    )?;
  } else {
    let forecast = model.predict(&input.future.rows())?;
    if mode.starts_with("--verify") {
      let saved = SavedModel::new(&model)?;
      return saved.forecast_evidence(&forecast, &input.future.timestamps);
    }
    ensure(
      forecast.yhat.len() == length,
      "forecast omitted requested rows",
    )?;
  }

  Ok(json!({ "status": "passed" }))
}

fn execute() -> Result<()> {
  let args: Vec<_> = env::args().skip(1).collect();
  let Some(mode) = args.first().map(String::as_str) else {
    return coordinate();
  };
  match mode {
    "--differential" => return differential(),
    "--differential-worker" => {
      let case = serde_json::from_reader(BufReader::new(io::stdin().lock()))?;
      println!("{PROTOCOL}{}", differential_case(&case));
      return Ok(());
    }
    "--metric-parity" => {
      let request = serde_json::from_reader(BufReader::new(io::stdin().lock()))?;
      println!("{}", json!(evaluation::metric_parity(request)?));
      return Ok(());
    }
    _ => {}
  }

  let case_path = args.get(1).ok_or("missing worker case path")?;
  let case = serde_json::from_reader(BufReader::new(File::open(case_path)?))?;
  let dataset = input::dataset(&case)?;
  let result = match mode {
    "--worker" => worker(
      &case,
      case_path,
      &dataset,
      args.get(2).ok_or("missing run index")?.parse()?,
      args.get(3).ok_or("missing stage")?,
    )?,
    "--cold"
    | "--cold-uncertainty"
    | "--cold-evaluation"
    | "--restored"
    | "--restored-uncertainty"
    | "--verify-restored"
    | "--verify-restored-uncertainty" => process_phase(&case, &dataset, mode)?,
    _ => return Err(format!("unknown adapter mode {mode}").into()),
  };
  println!("{PROTOCOL}{result}");
  Ok(())
}

fn main() -> Result<()> {
  execute()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn completed_worker_is_rejected_after_the_absolute_deadline() {
    let mut process = Command::new("true").process_group(0).spawn().unwrap();
    assert!(process.wait().unwrap().success());
    assert!(matches!(
      wait_for_worker(&mut process, WorkerScope::Case, Instant::now()),
      Err(WorkerError::Timeout)
    ));
  }

  #[test]
  fn case_group_is_terminated_when_worker_exits_or_times_out() {
    adopt_orphans().unwrap();

    // Leave a nested process holding both protocol pipes open when the worker exits.
    let mut exits = Command::new("sh");
    exits.args([
      "-c",
      &format!(r#"sleep 30 & printf '%s{{"descendant":%s}}\n' '{PROTOCOL}' "$!""#),
    ]);
    let output = run_child(
      exits,
      Instant::now() + Duration::from_secs(5),
      WorkerScope::Case,
      None,
    )
    .unwrap();
    let descendant = output["descendant"].as_i64().unwrap() as libc::pid_t;
    if cfg!(target_os = "linux") {
      // SAFETY: signal 0 probes the recorded process without sending a signal.
      assert_eq!(unsafe { libc::kill(descendant, 0) }, -1);
      assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
    }

    let mut hangs = Command::new("sh");
    hangs.args(["-c", "sleep 30 & wait"]);
    let started = Instant::now();
    let output = run_child(
      hangs,
      started + Duration::from_millis(250),
      WorkerScope::Case,
      None,
    );
    assert!(matches!(output, Err(WorkerError::Timeout)));
    assert!(
      started.elapsed() < Duration::from_secs(10),
      "a descendant held the worker pipes open"
    );
  }

  #[test]
  fn fresh_worker_requires_a_complete_success_acknowledgement() {
    for payload in ["{", "{}", r#"{"status":"failed"}"#, r#"{"other":"passed"}"#] {
      let stdout = format!("log line\n{PROTOCOL}{payload}\n");
      assert!(
        !parse_worker_protocol(stdout.as_bytes())
          .is_ok_and(|output| require_worker_acknowledgement(&output).is_ok())
      );
    }

    let passed = format!("{PROTOCOL}{{\"status\":\"passed\"}}\n");
    assert!(parse_worker_protocol(passed.repeat(2).as_bytes()).is_err());
    let output = parse_worker_protocol(passed.as_bytes()).unwrap();
    require_worker_acknowledgement(&output).unwrap();
  }
}
