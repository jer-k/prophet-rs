use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{SecondsFormat, Utc};
use prophet_core::prophet::{Error as ProphetError, FittedProphet, PiecewiseMapError};
use serde::Deserialize;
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

fn child(
  case: &Case,
  args: &[&str],
  payload: Option<&[u8]>,
) -> std::result::Result<Value, WorkerError> {
  let failed = |error: io::Error| WorkerError::Failed(error.to_string());
  let mut process = Command::new(env::current_exe().map_err(failed)?)
    .args(args)
    .stdin(if payload.is_some() {
      Stdio::piped()
    } else {
      Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .map_err(failed)?;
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

    let status = process
      .wait_timeout(Duration::from_secs(case.timeout_seconds))
      .map_err(failed)?;
    let Some(status) = status else {
      let _ = process.kill();
      let _ = process.wait();
      return Err(WorkerError::Timeout);
    };

    let stdout = out
      .join()
      .map_err(|_| WorkerError::Failed("worker output reader panicked".into()))?
      .map_err(failed)?;
    let stderr = err
      .join()
      .map_err(|_| WorkerError::Failed("worker error reader panicked".into()))?
      .map_err(failed)?;
    if !status.success() {
      return Err(WorkerError::Failed(
        String::from_utf8_lossy(&stderr)
          .trim()
          .chars()
          .take(4_000)
          .collect(),
      ));
    }
    writer
      .join()
      .map_err(|_| WorkerError::Failed("worker input writer panicked".into()))?
      .map_err(failed)?;
    if stdout.len() as u64 > MAX_WORKER_BYTES {
      return Err(WorkerError::Failed(
        "worker exceeded the protocol size limit".into(),
      ));
    }
    let line = String::from_utf8_lossy(&stdout)
      .lines()
      .rev()
      .find_map(|line| line.strip_prefix(PROTOCOL))
      .map(str::to_owned)
      .ok_or_else(|| WorkerError::Failed("worker omitted its result protocol".into()))?;
    serde_json::from_str(&line).map_err(|error| WorkerError::Failed(error.to_string()))
  })
}

fn fresh(case: &Case, mode: &str, payload: Option<&[u8]>) -> Result<Value> {
  let output = child(case, &[mode, &case.id], payload).map_err(|error| match error {
    WorkerError::Timeout => format!("{mode} worker exceeded {} seconds", case.timeout_seconds),
    WorkerError::Failed(error) => format!("{mode} worker failed: {error}"),
  })?;
  Ok(output)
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

fn measurement(case: &Case, dataset: &Dataset, run: usize, phase: &str) -> Result<Value> {
  let input = Input::new(dataset)?;
  let comparison = if case.workload.uncertainty.is_some() && case.workload.mcmc.is_none() {
    "scalar-process-different-public-work"
  } else {
    &case.workload.comparison.kind
  };
  let times = if case.workload.kind == Kind::Evaluation {
    match phase {
      "evaluation-input-conversion" => measure(case, || Input::new(dataset))?,
      "evaluation-plan" => measure(case, || evaluation::plan(case, &input))?,
      "evaluation-point" => measure(case, || evaluation::evaluate(case, &input, false))?,
      "evaluation-intervals" => measure(case, || evaluation::evaluate(case, &input, true))?,
      "evaluation-metrics" | "evaluation-metrics-monthly" => {
        let rows = evaluation::evaluate(case, &input, false)?;
        measure(case, || {
          evaluation::metrics(&rows, &case.workload, phase == "evaluation-metrics-monthly")
        })?
      }
      "cold-first-evaluation" => samples(case, || fresh(case, "--cold-evaluation", None))?,
      _ => return Err(format!("unsupported evaluation phase {phase}").into()),
    }
  } else {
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
      "cold-first-forecast" => samples(case, || fresh(case, "--cold", None))?,
      "model-json-encode" => measure(case, || Ok(serde_json::to_vec(&model)?))?,
      "model-json-decode" => measure(case, || {
        Ok(serde_json::from_slice::<FittedProphet>(&encoded)?)
      })?,
      "fresh-process-restored-predict" => {
        samples(case, || fresh(case, "--restored", Some(&encoded)))?
      }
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
      "cold-first-uncertainty" => samples(case, || fresh(case, "--cold-uncertainty", None))?,
      "fresh-process-restored-uncertainty" => samples(case, || {
        fresh(case, "--restored-uncertainty", Some(&encoded))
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

fn worker(case: &Case, dataset: &Dataset, run: usize, stage: &str) -> Result<Value> {
  let mut output = json!({ "measurements": [] });
  if stage != "timing" {
    output["correctness"] = if case.workload.kind == Kind::Evaluation {
      evaluation::correctness(case, dataset, run)?
    } else {
      projection::correctness(case, dataset, run)?
    };
  }
  if stage != "correctness" {
    let measurements = case
      .phases
      .iter()
      .map(|phase| measurement(case, dataset, run, phase))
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

  for case in input::cases()? {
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

    for run in 0..case.independent_runs {
      let output = child(
        &case,
        &["--worker", &case.id, &run.to_string(), &stage],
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
          result["failures"].as_array_mut().ok_or("invalid failures list")?.push(json!({
            "caseId": case.id, "implementation": IMPLEMENTATION, "run": run,
            "stage": failure_stage, "message": if message.is_empty() { "Worker failed".into() } else { message },
          }));
        }
      }
    }
  }
  result["generatedAt"] = json!(Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true));
  result["environment"] = environment()?;
  result["measurements"] = json!(measurements);
  let mut file = BufWriter::new(File::create(output)?);
  serde_json::to_writer_pretty(&mut file, &result)?;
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
      Some(ProphetError::Fit(error)) => matches!(
        error,
        PiecewiseMapError::InsufficientObservations
          | PiecewiseMapError::InvalidObservation
          | PiecewiseMapError::InvalidConfiguration
          | PiecewiseMapError::ZeroTimeRange
      ),
      Some(ProphetError::Predict(_) | ProphetError::Sampling(_) | ProphetError::Intervals(_))
      | None => false,
      Some(_) => true,
    };
    let mut outcome = json!({ "caseId": case.id, "status": "failed", "stage": stage,
      "error": if model_error.is_some() { "ProphetError" } else { "AdapterError" },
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
  let root = env_path("DIFFERENTIAL_RUN_DIRECTORY", "/results");
  let cases: Vec<DifferentialCase> = serde_json::from_reader(File::open(root.join("cases.json"))?)?;
  let mut output = BufWriter::new(File::create(root.join("prophet-rs.jsonl"))?);

  for (index, case) in cases.iter().enumerate() {
    let outcome = differential_case(case);
    serde_json::to_writer(&mut output, &outcome)?;
    writeln!(output)?;
    output.flush()?;
    println!(
      "prophet-rs {}/{} {} {} {:.2}s",
      index + 1,
      cases.len(),
      case.id,
      outcome["status"].as_str().unwrap_or("unknown"),
      outcome["seconds"].as_f64().unwrap_or_default()
    );
  }
  Ok(())
}

fn process_phase(case: &Case, dataset: &Dataset, mode: &str) -> Result<Value> {
  let input = Input::new(dataset)?;
  if mode == "--cold-evaluation" {
    black_box(evaluation::evaluate(case, &input, false)?);
    return Ok(json!({ "status": "passed" }));
  }

  let model = if mode.contains("restored") {
    serde_json::from_reader(io::stdin().lock())?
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
      return Ok(json!(saved.forecasts(&forecast, &input.future.timestamps)?));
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
    "--metric-parity" => {
      let request = serde_json::from_reader(io::stdin().lock())?;
      println!("{}", json!(evaluation::metric_parity(request)?));
      return Ok(());
    }
    _ => {}
  }

  let id = args.get(1).ok_or("missing worker case ID")?;
  let case = input::cases()?
    .into_iter()
    .find(|case| case.id == *id)
    .ok_or("unknown worker case")?;
  let dataset = input::dataset(&case)?;
  let result = match mode {
    "--worker" => worker(
      &case,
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
