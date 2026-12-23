//! The `zsaz` Python module (PyO3). The batcher loop lives in `src/zsa0/az/gpu.py`:
//!
//! ```python
//! drv = zsaz.search_bench(model, threads=8)          # or zsaz.selfplay(cfg_json, out_dir)
//! q = drv.queue
//! while True:
//!     ids, rows, n, status = q.next_batch_into(planes_buf, scalars_buf, 2000, 1)  # GIL released
//!     if n:
//!         q.submit(ids, model_outputs[:n])           # [n, 13]: policy 5 | value 4 | aux 4
//!     elif status in ("finished", "shutdown"):
//!         break
//! result = drv.join()
//! ```
//!
//! Waiting (`next_batch_into`, `submit`, `join`) releases the GIL; `join` checks for Ctrl-C
//! every 20 ms and then shuts the queue down, so no game thread outlives an interrupted run.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use zsbot_az::features::{plane, FEATURE_VERSION, N_ACTIONS, N_SCALARS};
use zsbot_az::net::Net;

use crate::drivers::{self, Backend, BenchConfig, ParityConfig, Progress, Runner};
use crate::positions;
use crate::queue::{BatchStatus, EvalQueue, QueueStats, HIST_BUCKETS, MAX_REQUEST_ROWS, OUT_WIDTH};

fn json_to_py(py: Python<'_>, v: &Value) -> PyResult<PyObject> {
    Ok(py.import_bound("json")?.call_method1("loads", (v.to_string(),))?.unbind())
}

fn stats_json(s: &QueueStats) -> Value {
    let hist: Vec<Value> = (0..HIST_BUCKETS)
        .filter(|&k| s.hist[k] > 0)
        .map(|k| serde_json::json!({"rows_from": 1u64 << k, "rows_below": if k + 1 < HIST_BUCKETS { Some(1u64 << (k + 1)) } else { None }, "batches": s.hist[k]}))
        .collect();
    serde_json::json!({
        "requests": s.requests, "rows": s.rows, "batches": s.batches, "max_batch_rows": s.max_batch_rows,
        "mean_batch_rows": s.rows as f64 / (s.batches.max(1)) as f64, "hist": hist,
        "consumer_wait_s": s.consumer_wait_s, "producer_wait_s": s.producer_wait_s, "failed": s.failed,
        "producers": s.producers, "queued": s.queued, "in_flight": s.in_flight, "closed": s.closed, "shutdown": s.shutdown,
    })
}

fn status_name(s: &BatchStatus) -> &'static str {
    match s {
        BatchStatus::Batch => "batch",
        BatchStatus::Empty => "empty",
        BatchStatus::Finished => "finished",
        BatchStatus::Shutdown(_) => "shutdown",
    }
}

/// The request queue between the game threads and the batcher (see `queue.rs`).
#[pyclass(name = "EvalQueue", module = "zsaz", frozen)]
#[derive(Clone)]
struct PyEvalQueue {
    inner: Arc<EvalQueue>,
}

#[pymethods]
impl PyEvalQueue {
    /// A standalone queue for inputs of crop radius `radius` (drivers create their own).
    #[new]
    fn new(radius: usize) -> PyResult<Self> {
        if !(1..=25).contains(&radius) {
            return Err(PyValueError::new_err(format!("radius {radius} out of range")));
        }
        Ok(PyEvalQueue { inner: EvalQueue::new(radius) })
    }

    #[getter]
    fn plane_len(&self) -> usize {
        self.inner.plane_len
    }
    #[getter]
    fn n_scalars(&self) -> usize {
        self.inner.n_scalars
    }
    #[getter]
    fn side(&self) -> usize {
        self.inner.side
    }
    #[getter]
    fn planes(&self) -> usize {
        self.inner.planes
    }
    #[getter]
    fn out_width(&self) -> usize {
        OUT_WIDTH
    }

    /// Fills `planes` (float32, C order, `[cap, P, S, S]` or `[cap * P * S * S]`) and `scalars`
    /// (`[cap, 171]`) with whole queued requests, FIFO, up to `cap` rows, after waiting up to
    /// `timeout_us` for `min_rows` rows (it returns earlier when nothing more can arrive).
    /// Returns `(ids uint64[k], rows uint32[k], n_rows, status)`, status one of "batch",
    /// "empty", "finished", "shutdown". The GIL is released while waiting.
    #[pyo3(signature = (planes, scalars, timeout_us=2000, min_rows=1))]
    #[allow(clippy::type_complexity)]
    fn next_batch_into<'py>(
        &self,
        py: Python<'py>,
        mut planes: PyReadwriteArrayDyn<'py, f32>,
        mut scalars: PyReadwriteArrayDyn<'py, f32>,
        timeout_us: u64,
        min_rows: usize,
    ) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u32>>, usize, &'static str)> {
        if !planes.is_c_contiguous() || !scalars.is_c_contiguous() {
            return Err(PyValueError::new_err("planes and scalars must be C-contiguous float32 arrays"));
        }
        let p = planes.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let s = scalars.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let q = self.inner.clone();
        let batch = py.allow_threads(move || q.next_batch_into(p, s, Duration::from_micros(timeout_us), min_rows)).map_err(PyValueError::new_err)?;
        let status = status_name(&batch.status);
        Ok((PyArray1::from_vec_bound(py, batch.ids), PyArray1::from_vec_bound(py, batch.rows), batch.n_rows, status))
    }

    /// Allocating form of `next_batch_into` (simpler, one copy more): up to `max_batch` rows.
    /// Returns `(planes float32[n, P, S, S], scalars float32[n, 171], ids, rows, status)`.
    #[pyo3(signature = (max_batch=1024, timeout_us=2000, min_rows=1))]
    #[allow(clippy::type_complexity)]
    fn next_batch<'py>(
        &self,
        py: Python<'py>,
        max_batch: usize,
        timeout_us: u64,
        min_rows: usize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u32>>, &'static str)> {
        let q = self.inner.clone();
        let cap = max_batch.max(MAX_REQUEST_ROWS);
        let (mut planes, mut scalars) = (vec![0.0f32; cap * q.plane_len], vec![0.0f32; cap * q.n_scalars]);
        let batch = py
            .allow_threads(|| q.next_batch_into(&mut planes, &mut scalars, Duration::from_micros(timeout_us), min_rows))
            .map_err(PyValueError::new_err)?;
        let n = batch.n_rows;
        planes.truncate(n * q.plane_len);
        scalars.truncate(n * q.n_scalars);
        let planes = PyArray1::from_vec_bound(py, planes).reshape([n, q.planes, q.side, q.side])?.into_any();
        let scalars = PyArray1::from_vec_bound(py, scalars).reshape([n, q.n_scalars])?.into_any();
        Ok((planes, scalars, PyArray1::from_vec_bound(py, batch.ids), PyArray1::from_vec_bound(py, batch.rows), status_name(&batch.status)))
    }

    /// Hands the outputs (`[n_rows, 12]` float32, rows in the order of `ids`) to the in-flight
    /// requests `ids` and wakes their game threads. Nothing is delivered on a mismatch.
    fn submit(&self, py: Python<'_>, ids: PyReadonlyArray1<'_, u64>, outputs: PyReadonlyArrayDyn<'_, f32>) -> PyResult<()> {
        if !outputs.is_c_contiguous() {
            return Err(PyValueError::new_err("outputs must be a C-contiguous float32 array"));
        }
        let ids: Vec<u64> = ids.as_array().iter().copied().collect();
        let out = outputs.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
        let q = self.inner.clone();
        py.allow_threads(move || q.submit(&ids, out)).map_err(PyValueError::new_err)
    }

    /// Fails the in-flight requests `ids` (their game threads abort); returns how many.
    fn fail(&self, ids: PyReadonlyArray1<'_, u64>, message: &str) -> usize {
        let ids: Vec<u64> = ids.as_array().iter().copied().collect();
        self.inner.fail(&ids, message)
    }

    /// Fails everything pending and everything later; every game thread aborts.
    #[pyo3(signature = (reason="shutdown requested"))]
    fn shutdown(&self, reason: &str) {
        self.inner.shutdown(reason);
    }

    /// No more producers will register.
    fn close(&self) {
        self.inner.close();
    }

    #[getter]
    fn finished(&self) -> bool {
        self.inner.is_finished()
    }

    #[getter]
    fn is_shutdown(&self) -> bool {
        self.inner.is_shutdown()
    }

    /// Counters: requests, rows, batches, batch-size histogram, wait times, producers, ...
    fn stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        json_to_py(py, &stats_json(&self.inner.stats()))
    }
}

/// A workload running on its own threads (search benchmark, parity run, self-play, echo).
#[pyclass(name = "Driver", module = "zsaz", frozen)]
struct PyDriver {
    runner: Mutex<Runner>,
    queue: Option<Arc<EvalQueue>>,
    progress: Arc<Progress>,
    kind: &'static str,
}

impl PyDriver {
    fn new(runner: Runner, kind: &'static str) -> PyDriver {
        let (queue, progress) = (runner.queue.clone(), runner.progress.clone());
        PyDriver { runner: Mutex::new(runner), queue, progress, kind }
    }

    fn finished(&self) -> bool {
        self.runner.lock().unwrap_or_else(|e| e.into_inner()).is_finished()
    }
}

#[pymethods]
impl PyDriver {
    /// The queue to serve (None for the CPU backend, which needs no batcher).
    #[getter]
    fn queue(&self) -> Option<PyEvalQueue> {
        self.queue.clone().map(|inner| PyEvalQueue { inner })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    fn done(&self) -> bool {
        self.finished()
    }

    /// Live counters (ticks, searches, sims, evals, games, rates, queue state; for self-play
    /// only elapsed_s, games and the queue).
    fn progress(&self, py: Python<'_>) -> PyResult<PyObject> {
        let v = self.runner.lock().unwrap_or_else(|e| e.into_inner()).progress_json();
        json_to_py(py, &v)
    }

    /// Graceful stop: game threads finish their current tick and leave.
    fn stop(&self) {
        self.progress.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Stops and fails every pending evaluation (every game thread aborts at once).
    #[pyo3(signature = (reason="shutdown requested"))]
    fn shutdown(&self, reason: &str) {
        self.stop();
        if let Some(q) = &self.queue {
            q.shutdown(reason);
        }
    }

    /// Waits for the workload (GIL released) and returns its result. Ctrl-C shuts the queue
    /// down, waits for the threads, and re-raises KeyboardInterrupt.
    fn join(&self, py: Python<'_>) -> PyResult<PyObject> {
        let mut interrupted: Option<PyErr> = None;
        while !self.finished() {
            py.allow_threads(|| std::thread::sleep(Duration::from_millis(20)));
            if interrupted.is_none() {
                if let Err(e) = py.check_signals() {
                    self.shutdown("interrupted");
                    interrupted = Some(e);
                }
            }
        }
        let result = self.runner.lock().unwrap_or_else(|e| e.into_inner()).join();
        if let Some(e) = interrupted {
            return Err(e);
        }
        match result {
            Ok(v) => json_to_py(py, &v),
            Err(e) => Err(PyRuntimeError::new_err(e)),
        }
    }
}

fn backend(name: &str) -> PyResult<Backend> {
    match name {
        "batched" => Ok(Backend::Batched),
        "cpu" => Ok(Backend::Cpu),
        other => Err(PyValueError::new_err(format!("backend {other:?}: use 'batched' or 'cpu'"))),
    }
}

/// Self-play without recording on `threads` game threads (`GenConfig` search settings), the
/// network through the queue (`backend="batched"`) or the Rust CPU kernels (`"cpu"`).
#[pyfunction]
#[pyo3(signature = (model, threads=4, sims=64, fast_sims=16, full_prob=0.25, max_ticks=2000, games=0, seconds=10.0, seed=1,
                    backend="batched", c_puct=1.5, fpu=0.2, dirichlet_alpha=0.5, dirichlet_frac=0.25, max_depth=64,
                    temperature=1.0, temperature_late=0.3, temperature_ticks=50))]
#[allow(clippy::too_many_arguments)]
fn search_bench(
    model: &str,
    threads: usize,
    sims: usize,
    fast_sims: usize,
    full_prob: f64,
    max_ticks: i32,
    games: usize,
    seconds: f64,
    seed: i64,
    backend: &str,
    c_puct: f32,
    fpu: f32,
    dirichlet_alpha: f32,
    dirichlet_frac: f32,
    max_depth: usize,
    temperature: f32,
    temperature_late: f32,
    temperature_ticks: i32,
) -> PyResult<PyDriver> {
    let b = self::backend(backend)?;
    let cfg = BenchConfig {
        threads,
        sims,
        fast_sims,
        full_prob,
        c_puct,
        fpu,
        dirichlet_alpha,
        dirichlet_frac,
        max_depth,
        temperature,
        temperature_late,
        temperature_ticks,
        max_ticks,
        games,
        seconds,
        seed,
    };
    let runner = drivers::spawn_search_bench(Path::new(model), cfg, b).map_err(PyValueError::new_err)?;
    Ok(PyDriver::new(runner, "search_bench"))
}

/// `BatchedEvaluator` (served by the caller) vs `NetEvaluator` (Rust CPU) on the states of
/// `games` greedy games: raw outputs, priors, values and paired searches.
#[pyfunction]
#[pyo3(signature = (model, games=2, every=20, max_ticks=400, threads=2, search_sims=32, seed=7))]
fn parity_run(model: &str, games: usize, every: usize, max_ticks: i32, threads: usize, search_sims: usize, seed: i32) -> PyResult<PyDriver> {
    let cfg = ParityConfig { games, every, max_ticks, seed, threads, search_sims };
    let runner = drivers::spawn_parity(Path::new(model), cfg).map_err(PyValueError::new_err)?;
    Ok(PyDriver::new(runner, "parity"))
}

/// Self-play: `config_json` is a `zsbot_az::selfplay::GenConfig` (as for
/// `zs-az-selfplay --config`), shards go to `out_dir` exactly as the CPU generator writes them.
/// `backend="batched"`: the caller serves `driver.queue`; `"cpu"`: the CPU generator itself.
#[pyfunction]
#[pyo3(signature = (config_json, out_dir, backend="batched"))]
fn selfplay(config_json: &str, out_dir: &str, backend: &str) -> PyResult<PyDriver> {
    let b = self::backend(backend)?;
    #[cfg(zsaz_selfplay)]
    {
        let cfg: zsbot_az::selfplay::GenConfig = serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(format!("config: {e}")))?;
        let runner = crate::selfplay::spawn_selfplay(cfg, PathBuf::from(out_dir), b).map_err(PyValueError::new_err)?;
        Ok(PyDriver::new(runner, "selfplay"))
    }
    #[cfg(not(zsaz_selfplay))]
    {
        let _ = (config_json, PathBuf::from(out_dir), b);
        Err(PyRuntimeError::new_err(
            "this zsaz build has no batched self-play: zsbot_az::selfplay lacks the run_with hook (docs/GPU.md); rebuild zsaz after applying it",
        ))
    }
}

/// Test producers: `threads` threads send `requests` synthetic requests each to `queue`; the
/// consumer must answer column `c` of a row with `planes[0] + (c + 1) * scalars[0] + scalars[1]`.
#[pyfunction]
#[pyo3(signature = (queue, threads=4, requests=200, seed=1))]
fn echo_producers(queue: &PyEvalQueue, threads: usize, requests: usize, seed: u64) -> PyDriver {
    PyDriver::new(drivers::spawn_echo(queue.inner.clone(), threads, requests, seed), "echo")
}

/// Encoded inputs of all four animals of states from greedy games, every `every` ticks:
/// `(planes [n, P, S, S], scalars [n, 171], legal uint8 [n])`.
#[pyfunction]
#[pyo3(signature = (radius, games=1, every=10, max_ticks=300, seed=11))]
#[allow(clippy::type_complexity)]
fn greedy_positions<'py>(
    py: Python<'py>,
    radius: usize,
    games: usize,
    every: usize,
    max_ticks: i32,
    seed: i32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyArray1<u8>>)> {
    if !(1..=25).contains(&radius) {
        return Err(PyValueError::new_err(format!("radius {radius} out of range")));
    }
    let (planes, scalars, legal) = py.allow_threads(|| {
        let states = positions::greedy_states(games, every, max_ticks, seed);
        positions::encode_states(&states, radius)
    });
    let n = legal.len();
    let side = 2 * radius + 1;
    let planes = PyArray1::from_vec_bound(py, planes).reshape([n, plane::COUNT, side, side])?.into_any();
    let scalars = PyArray1::from_vec_bound(py, scalars).reshape([n, N_SCALARS])?.into_any();
    Ok((planes, scalars, PyArray1::from_vec_bound(py, legal)))
}

/// The Rust CPU forward pass (`zsbot_az::net`, the AVX2 kernels the bot uses) of an exported
/// net on `planes` / `scalars`: `[n, 13]` raw outputs (policy | value | aux).
#[pyfunction]
#[pyo3(signature = (model, planes, scalars, batch=64))]
fn rust_forward<'py>(py: Python<'py>, model: &str, planes: PyReadonlyArrayDyn<'py, f32>, scalars: PyReadonlyArrayDyn<'py, f32>, batch: usize) -> PyResult<Bound<'py, PyAny>> {
    let net = Net::load(Path::new(model)).map_err(PyValueError::new_err)?;
    if !planes.is_c_contiguous() || !scalars.is_c_contiguous() {
        return Err(PyValueError::new_err("planes and scalars must be C-contiguous float32 arrays"));
    }
    let p = planes.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let s = scalars.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n = s.len() / net.config.scalars;
    if s.len() != n * net.config.scalars || p.len() != n * net.plane_len() {
        return Err(PyValueError::new_err(format!(
            "inputs do not match the net: {} plane floats and {} scalars for {} floats per row",
            p.len(),
            s.len(),
            net.plane_len()
        )));
    }
    let out = py.allow_threads(|| positions::rust_forward(&net, p, s, batch));
    Ok(PyArray1::from_vec_bound(py, out).reshape([n, OUT_WIDTH])?.into_any())
}

/// The feature layout (`zsbot_az::features::scalar_layout`: plane and scalar names, mirror
/// groups), as in the shard metadata.
#[pyfunction]
fn feature_layout(py: Python<'_>) -> PyResult<PyObject> {
    json_to_py(py, &zsbot_az::features::scalar_layout())
}

/// The `NetConfig` of an exported net (plus parameters and MFLOP per evaluation).
#[pyfunction]
fn model_config(py: Python<'_>, model: &str) -> PyResult<PyObject> {
    let net = Net::load(Path::new(model)).map_err(PyValueError::new_err)?;
    let mut v = serde_json::to_value(&net.config).map_err(|e| PyValueError::new_err(e.to_string()))?;
    v["params"] = serde_json::json!(net.config.params());
    v["mflops"] = serde_json::json!(net.config.flops() / 1e6);
    json_to_py(py, &v)
}

#[pymodule]
fn zsaz(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEvalQueue>()?;
    m.add_class::<PyDriver>()?;
    m.add_function(wrap_pyfunction!(search_bench, m)?)?;
    m.add_function(wrap_pyfunction!(parity_run, m)?)?;
    m.add_function(wrap_pyfunction!(selfplay, m)?)?;
    m.add_function(wrap_pyfunction!(echo_producers, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_positions, m)?)?;
    m.add_function(wrap_pyfunction!(rust_forward, m)?)?;
    m.add_function(wrap_pyfunction!(model_config, m)?)?;
    m.add_function(wrap_pyfunction!(feature_layout, m)?)?;
    m.add("HAS_SELFPLAY", crate::HAS_SELFPLAY)?;
    m.add("OUT_WIDTH", OUT_WIDTH)?;
    m.add("N_SCALARS", N_SCALARS)?;
    m.add("N_PLANES", plane::COUNT)?;
    m.add("N_ACTIONS", N_ACTIONS)?;
    m.add("FEATURE_VERSION", FEATURE_VERSION)?;
    m.add("MAX_REQUEST_ROWS", MAX_REQUEST_ROWS)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
