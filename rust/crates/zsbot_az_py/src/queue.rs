//! The evaluation queue between game threads (producers) and a batcher (consumer).
//!
//! A producer ([`Client`]) encodes a state into its own buffers, [`Client::eval`] moves them
//! into the queue as one *request* (1 to [`MAX_REQUEST_ROWS`] rows, one per animal) and blocks
//! on the client's private mailbox. A consumer ([`EvalQueue::next_batch_into`], called by the
//! Python batcher with the GIL released) copies whole requests into its batch buffers (FIFO),
//! evaluates them and hands the outputs back with [`EvalQueue::submit`], which wakes exactly the
//! producers of those requests. Request ids are unique for the queue's lifetime, so a result
//! can only reach the request it was computed for: `submit` checks every id and the row count
//! before it delivers anything.
//!
//! Every producer has at most one outstanding request, which gives the consumer an exact
//! "nothing more can arrive" test: when the queued plus in-flight requests equal the registered
//! producers, `next_batch_into` returns at once instead of waiting for `min_rows` or the
//! timeout (and an empty batch when everything is in flight, so a pipelined consumer goes on to
//! submit). Shutdown ([`EvalQueue::shutdown`]: Ctrl-C, a Python exception, a dropped driver)
//! fails every queued and in-flight request and every later one, so no producer can block
//! forever; [`EvalQueue::fail`] fails selected requests only. After [`EvalQueue::close`] (no
//! more producers will register) the consumer sees [`BatchStatus::Finished`] once the last
//! producer has gone.
//!
//! Buffers move with the request and come back with the result, so the steady state allocates
//! nothing; the consumer copies rows into its batch buffers outside the lock.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use zsbot_az::features::{N_ACTIONS, N_SCALARS};
use zsbot_az::net::{NetOut, N_AUX, N_VALUE};

/// Output row width: policy logits (5) | placement logits (4) | aux (3), as `NetOut`.
pub const OUT_WIDTH: usize = N_ACTIONS + N_VALUE + N_AUX;
/// Rows per request (one per animal; the search evaluates all four animals of a state).
pub const MAX_REQUEST_ROWS: usize = zsbot_az::search::MAX_ANIMALS;
/// Batch-size histogram buckets: rows in `[2^k, 2^(k+1))`, the last one open.
pub const HIST_BUCKETS: usize = 14;

/// Why a request was not evaluated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The queue was shut down (with this reason).
    Shutdown(String),
    /// The consumer failed this request ([`EvalQueue::fail`]).
    Failed(String),
}

impl std::fmt::Display for QueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QueueError::Shutdown(m) => write!(f, "evaluation queue shut down: {m}"),
            QueueError::Failed(m) => write!(f, "evaluation failed: {m}"),
        }
    }
}

impl std::error::Error for QueueError {}

struct Request {
    id: u64,
    rows: usize,
    planes: Vec<f32>,
    scalars: Vec<f32>,
    outs: Vec<NetOut>,
    mailbox: Arc<Mailbox>,
}

enum Outcome {
    Done(Request),
    Failed(Request, QueueError),
}

/// A producer's private reply slot (one waiter, so no thundering herd).
#[derive(Default)]
struct Mailbox {
    slot: Mutex<Option<Outcome>>,
    cv: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panicking thread cannot leave the queue's data half-updated (every critical section
    // only moves whole requests), so a poisoned lock is still consistent.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Mailbox {
    fn deliver(&self, o: Outcome) {
        *lock(&self.slot) = Some(o);
        self.cv.notify_one();
    }

    fn wait(&self) -> Outcome {
        let mut s = lock(&self.slot);
        loop {
            if let Some(o) = s.take() {
                return o;
            }
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// What [`EvalQueue::next_batch_into`] returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchStatus {
    /// `ids` holds at least one request.
    Batch,
    /// Nothing to evaluate now (timeout, or every outstanding request is already in flight).
    Empty,
    /// Closed, every producer has gone and nothing is left: the consumer can stop.
    Finished,
    /// Shut down (with the reason).
    Shutdown(String),
}

/// One batch handed to the consumer: requests `ids` (in buffer order), their row counts, and
/// the total rows written to the buffers.
#[derive(Clone, Debug)]
pub struct Batch {
    pub status: BatchStatus,
    pub ids: Vec<u64>,
    pub rows: Vec<u32>,
    pub n_rows: usize,
}

impl Batch {
    fn empty(status: BatchStatus) -> Batch {
        Batch { status, ids: Vec::new(), rows: Vec::new(), n_rows: 0 }
    }
}

/// Counters for the batcher's report.
#[derive(Clone, Debug, Default)]
pub struct QueueStats {
    pub requests: u64,
    pub rows: u64,
    pub batches: u64,
    pub max_batch_rows: usize,
    /// Batches by rows: bucket `k` counts batches with `2^k <= rows < 2^(k+1)`.
    pub hist: [u64; HIST_BUCKETS],
    /// Time consumers spent inside `next_batch_into` (waiting for work, mostly).
    pub consumer_wait_s: f64,
    /// Time producers spent blocked in [`Client::eval`] (queue + evaluation latency).
    pub producer_wait_s: f64,
    pub failed: u64,
    pub producers: usize,
    pub queued: usize,
    pub in_flight: usize,
    pub closed: bool,
    pub shutdown: Option<String>,
}

struct State {
    queue: VecDeque<Request>,
    queued_rows: usize,
    in_flight: HashMap<u64, Request>,
    next_id: u64,
    producers: usize,
    closed: bool,
    shutdown: Option<String>,
    requests: u64,
    rows: u64,
    batches: u64,
    max_batch_rows: usize,
    hist: [u64; HIST_BUCKETS],
    failed: u64,
}

/// See the module docs. Shared as `Arc<EvalQueue>`.
pub struct EvalQueue {
    /// Input floats per row: `planes * side * side`.
    pub plane_len: usize,
    /// Scalars per row ([`N_SCALARS`]).
    pub n_scalars: usize,
    /// Crop side and plane count (for reshaping on the Python side).
    pub side: usize,
    pub planes: usize,
    state: Mutex<State>,
    work: Condvar,
    consumer_wait_ns: AtomicU64,
    producer_wait_ns: AtomicU64,
}

impl EvalQueue {
    /// A queue for inputs of crop radius `radius` (the network's).
    pub fn new(radius: usize) -> Arc<EvalQueue> {
        let side = 2 * radius + 1;
        let planes = zsbot_az::features::plane::COUNT;
        Arc::new(EvalQueue {
            plane_len: planes * side * side,
            n_scalars: N_SCALARS,
            side,
            planes,
            state: Mutex::new(State {
                queue: VecDeque::new(),
                queued_rows: 0,
                in_flight: HashMap::new(),
                next_id: 1,
                producers: 0,
                closed: false,
                shutdown: None,
                requests: 0,
                rows: 0,
                batches: 0,
                max_batch_rows: 0,
                hist: [0; HIST_BUCKETS],
                failed: 0,
            }),
            work: Condvar::new(),
            consumer_wait_ns: AtomicU64::new(0),
            producer_wait_ns: AtomicU64::new(0),
        })
    }

    /// Registers a producer. It counts until the [`Client`] is dropped.
    pub fn client(self: &Arc<Self>) -> Client {
        lock(&self.state).producers += 1;
        Client {
            queue: self.clone(),
            mailbox: Arc::new(Mailbox::default()),
            planes: vec![0.0; MAX_REQUEST_ROWS * self.plane_len],
            scalars: vec![0.0; MAX_REQUEST_ROWS * self.n_scalars],
            outs: vec![NetOut::default(); MAX_REQUEST_ROWS],
        }
    }

    /// No more producers will register: once the last one has gone and nothing is queued the
    /// consumer gets [`BatchStatus::Finished`].
    pub fn close(&self) {
        lock(&self.state).closed = true;
        self.work.notify_all();
    }

    pub fn is_shutdown(&self) -> bool {
        lock(&self.state).shutdown.is_some()
    }

    /// True once closed with no producer and nothing queued.
    pub fn is_finished(&self) -> bool {
        let st = lock(&self.state);
        st.closed && st.producers == 0 && st.queue.is_empty()
    }

    /// Fails every queued and in-flight request and every later one; wakes all consumers.
    /// The first reason sticks.
    pub fn shutdown(&self, reason: &str) {
        let (reqs, reason) = {
            let mut st = lock(&self.state);
            if st.shutdown.is_none() {
                st.shutdown = Some(reason.to_string());
            }
            let reason = st.shutdown.clone().unwrap_or_default();
            let mut reqs: Vec<Request> = st.queue.drain(..).collect();
            st.queued_rows = 0;
            reqs.extend(st.in_flight.drain().map(|(_, r)| r));
            st.failed += reqs.len() as u64;
            (reqs, reason)
        };
        self.work.notify_all();
        for r in reqs {
            let mb = r.mailbox.clone();
            mb.deliver(Outcome::Failed(r, QueueError::Shutdown(reason.clone())));
        }
    }

    /// Queues `req`; after a shutdown hands it back (boxed: the error path is rare).
    fn push(&self, mut req: Request) -> Result<(), Box<(Request, QueueError)>> {
        {
            let mut st = lock(&self.state);
            if let Some(m) = &st.shutdown {
                let m = m.clone();
                return Err(Box::new((req, QueueError::Shutdown(m))));
            }
            req.id = st.next_id;
            st.next_id += 1;
            st.queued_rows += req.rows;
            st.requests += 1;
            st.rows += req.rows as u64;
            st.queue.push_back(req);
        }
        self.work.notify_all();
        Ok(())
    }

    fn producer_left(&self) {
        lock(&self.state).producers -= 1;
        self.work.notify_all();
    }

    /// Waits up to `timeout` until `min_rows` rows are queued (or nothing more can arrive),
    /// then moves whole requests, FIFO, into `planes` (`[cap, plane_len]`) and `scalars`
    /// (`[cap, n_scalars]`) without exceeding the capacity `cap = scalars.len() / n_scalars`.
    /// The returned ids are in flight until [`EvalQueue::submit`] or [`EvalQueue::fail`].
    pub fn next_batch_into(&self, planes: &mut [f32], scalars: &mut [f32], timeout: Duration, min_rows: usize) -> Result<Batch, String> {
        let cap = scalars.len() / self.n_scalars;
        if cap < MAX_REQUEST_ROWS {
            return Err(format!("batch capacity {cap} rows is below one request ({MAX_REQUEST_ROWS} rows)"));
        }
        if planes.len() < cap * self.plane_len {
            return Err(format!("planes buffer has {} floats, {} rows need {}", planes.len(), cap, cap * self.plane_len));
        }
        let started = Instant::now();
        let deadline = started + timeout;
        let want = min_rows.clamp(1, cap);
        let mut taken: Vec<Request> = Vec::new();
        {
            let mut st = lock(&self.state);
            loop {
                if let Some(m) = &st.shutdown {
                    let m = m.clone();
                    drop(st);
                    self.add_consumer_wait(started);
                    return Ok(Batch::empty(BatchStatus::Shutdown(m)));
                }
                if st.queue.is_empty() {
                    if st.closed && st.producers == 0 {
                        drop(st);
                        self.add_consumer_wait(started);
                        return Ok(Batch::empty(BatchStatus::Finished));
                    }
                    if st.producers > 0 && st.in_flight.len() >= st.producers {
                        // Everything outstanding is already with a consumer: nothing can arrive
                        // until it is submitted.
                        drop(st);
                        self.add_consumer_wait(started);
                        return Ok(Batch::empty(BatchStatus::Empty));
                    }
                } else if st.queued_rows >= want || st.queue.len() + st.in_flight.len() >= st.producers {
                    break;
                }
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                st = self.work.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
            }
            let mut rows = 0;
            while let Some(front) = st.queue.front() {
                if rows + front.rows > cap {
                    break;
                }
                rows += front.rows;
                let r = st.queue.pop_front().expect("front");
                st.queued_rows -= r.rows;
                taken.push(r);
            }
        }
        // Until they are in flight the taken requests are owned here: a guard fails them if
        // anything below unwinds, so their producers cannot hang.
        let mut guard = Taken { queue: self, reqs: taken };
        let (pl, ns) = (self.plane_len, self.n_scalars);
        let mut off = 0;
        for r in &guard.reqs {
            planes[off * pl..(off + r.rows) * pl].copy_from_slice(&r.planes[..r.rows * pl]);
            scalars[off * ns..(off + r.rows) * ns].copy_from_slice(&r.scalars[..r.rows * ns]);
            off += r.rows;
        }
        let reqs = std::mem::take(&mut guard.reqs);
        let mut batch = Batch::empty(BatchStatus::Empty);
        let mut st = lock(&self.state);
        if let Some(m) = &st.shutdown {
            let m = m.clone();
            st.failed += reqs.len() as u64;
            drop(st);
            for r in reqs {
                r.mailbox.clone().deliver(Outcome::Failed(r, QueueError::Shutdown(m.clone())));
            }
            self.add_consumer_wait(started);
            return Ok(Batch::empty(BatchStatus::Shutdown(m)));
        }
        if !reqs.is_empty() {
            batch.status = BatchStatus::Batch;
            batch.n_rows = off;
            st.batches += 1;
            st.max_batch_rows = st.max_batch_rows.max(off);
            let bucket = (usize::BITS - 1 - off.leading_zeros()) as usize;
            st.hist[bucket.min(HIST_BUCKETS - 1)] += 1;
        }
        for r in reqs {
            batch.ids.push(r.id);
            batch.rows.push(r.rows as u32);
            st.in_flight.insert(r.id, r);
        }
        drop(st);
        self.add_consumer_wait(started);
        Ok(batch)
    }

    fn add_consumer_wait(&self, since: Instant) {
        self.consumer_wait_ns.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Delivers `outputs` (`[rows, OUT_WIDTH]`, rows in the order of `ids` and of each
    /// request's rows) to the in-flight requests `ids`. Checks everything first: unknown or
    /// repeated ids, or a row count that does not match, deliver nothing.
    pub fn submit(&self, ids: &[u64], outputs: &[f32]) -> Result<(), String> {
        let reqs = {
            let mut st = lock(&self.state);
            if let Some(m) = &st.shutdown {
                return Err(format!("evaluation queue shut down: {m}"));
            }
            let mut seen = HashSet::with_capacity(ids.len());
            let mut total = 0;
            for id in ids {
                let r = st.in_flight.get(id).ok_or_else(|| format!("request {id} is not in flight"))?;
                if !seen.insert(*id) {
                    return Err(format!("request {id} appears twice"));
                }
                total += r.rows;
            }
            if outputs.len() != total * OUT_WIDTH {
                return Err(format!("{} output floats for {} rows ({} expected)", outputs.len(), total, total * OUT_WIDTH));
            }
            ids.iter().map(|id| st.in_flight.remove(id).expect("checked")).collect::<Vec<_>>()
        };
        let mut off = 0;
        for mut r in reqs {
            for k in 0..r.rows {
                let row = &outputs[(off + k) * OUT_WIDTH..(off + k + 1) * OUT_WIDTH];
                let o = &mut r.outs[k];
                o.policy.copy_from_slice(&row[..N_ACTIONS]);
                o.value.copy_from_slice(&row[N_ACTIONS..N_ACTIONS + N_VALUE]);
                o.aux.copy_from_slice(&row[N_ACTIONS + N_VALUE..]);
            }
            off += r.rows;
            r.mailbox.clone().deliver(Outcome::Done(r));
        }
        Ok(())
    }

    /// Fails the in-flight requests `ids` (unknown ids are ignored); returns how many failed.
    pub fn fail(&self, ids: &[u64], message: &str) -> usize {
        let reqs: Vec<Request> = {
            let mut st = lock(&self.state);
            let reqs: Vec<Request> = ids.iter().filter_map(|id| st.in_flight.remove(id)).collect();
            st.failed += reqs.len() as u64;
            reqs
        };
        let n = reqs.len();
        for r in reqs {
            r.mailbox.clone().deliver(Outcome::Failed(r, QueueError::Failed(message.to_string())));
        }
        n
    }

    pub fn stats(&self) -> QueueStats {
        let st = lock(&self.state);
        QueueStats {
            requests: st.requests,
            rows: st.rows,
            batches: st.batches,
            max_batch_rows: st.max_batch_rows,
            hist: st.hist,
            consumer_wait_s: self.consumer_wait_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            producer_wait_s: self.producer_wait_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            failed: st.failed,
            producers: st.producers,
            queued: st.queue.len(),
            in_flight: st.in_flight.len(),
            closed: st.closed,
            shutdown: st.shutdown.clone(),
        }
    }
}

/// Requests between the queue and the in-flight table (see `next_batch_into`).
struct Taken<'a> {
    queue: &'a EvalQueue,
    reqs: Vec<Request>,
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        if self.reqs.is_empty() {
            return;
        }
        lock(&self.queue.state).failed += self.reqs.len() as u64;
        for r in self.reqs.drain(..) {
            r.mailbox.clone().deliver(Outcome::Failed(r, QueueError::Failed("consumer failed while copying the batch".into())));
        }
    }
}

/// A producer: owns its input/output buffers and its mailbox. Not `Clone`; one per game
/// thread. Dropping it unregisters the producer.
pub struct Client {
    queue: Arc<EvalQueue>,
    mailbox: Arc<Mailbox>,
    planes: Vec<f32>,
    scalars: Vec<f32>,
    outs: Vec<NetOut>,
}

impl Client {
    pub fn queue(&self) -> &Arc<EvalQueue> {
        &self.queue
    }

    /// The input buffers (`MAX_REQUEST_ROWS` rows each) to encode into before [`Client::eval`].
    pub fn buffers_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.planes, &mut self.scalars)
    }

    /// Submits the first `rows` rows of the buffers and blocks until they are evaluated.
    pub fn eval(&mut self, rows: usize) -> Result<&[NetOut], QueueError> {
        assert!((1..=MAX_REQUEST_ROWS).contains(&rows), "request of {rows} rows");
        let started = Instant::now();
        let req = Request {
            id: 0,
            rows,
            planes: std::mem::take(&mut self.planes),
            scalars: std::mem::take(&mut self.scalars),
            outs: std::mem::take(&mut self.outs),
            mailbox: self.mailbox.clone(),
        };
        let outcome = match self.queue.push(req) {
            Ok(()) => self.mailbox.wait(),
            Err(b) => {
                let (req, e) = *b;
                Outcome::Failed(req, e)
            }
        };
        self.queue.producer_wait_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let (req, err) = match outcome {
            Outcome::Done(r) => (r, None),
            Outcome::Failed(r, e) => (r, Some(e)),
        };
        self.planes = req.planes;
        self.scalars = req.scalars;
        self.outs = req.outs;
        match err {
            None => Ok(&self.outs[..rows]),
            Some(e) => Err(e),
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.queue.producer_left();
    }
}
