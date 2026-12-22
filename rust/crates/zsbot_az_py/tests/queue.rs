//! The evaluation queue: no mix-ups across threads, FIFO order, whole requests within the
//! capacity, every shutdown path (nobody blocks forever), selective failure, submit
//! validation, and the consumer's early-return rules.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use zsaz::queue::{BatchStatus, EvalQueue, QueueError, OUT_WIDTH};
use zsbots::rng::Rng64;

const RADIUS: usize = 2;

/// Output column `c` for an input row (what every consumer in these tests computes).
fn echo(planes0: f32, s0: f32, s1: f32, c: usize) -> f32 {
    planes0 + (c as f32 + 1.0) * s0 + s1
}

struct Consumer {
    planes: Vec<f32>,
    scalars: Vec<f32>,
}

impl Consumer {
    fn new(q: &EvalQueue, cap: usize) -> Consumer {
        Consumer { planes: vec![0.0; cap * q.plane_len], scalars: vec![0.0; cap * q.n_scalars] }
    }

    fn outputs(&self, q: &EvalQueue, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * OUT_WIDTH];
        for r in 0..n {
            let (p0, s0, s1) = (self.planes[r * q.plane_len], self.scalars[r * q.n_scalars], self.scalars[r * q.n_scalars + 1]);
            for c in 0..OUT_WIDTH {
                out[r * OUT_WIDTH + c] = echo(p0, s0, s1, c);
            }
        }
        out
    }
}

fn fill(client: &mut zsaz::queue::Client, rows: usize, tag: f32, k: f32, salt: f32) {
    let (pl, ns) = (client.queue().plane_len, client.queue().n_scalars);
    let (planes, scalars) = client.buffers_mut();
    for r in 0..rows {
        planes[r * pl] = tag + r as f32;
        scalars[r * ns] = k;
        scalars[r * ns + 1] = salt;
    }
}

fn wait_until(mut f: impl FnMut() -> bool, what: &str) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(20), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn many_producers_two_consumers_no_mixups() {
    let q = EvalQueue::new(RADIUS);
    let (producers, requests) = (8usize, 400usize);
    let mismatches = AtomicU64::new(0);
    let served_rows = AtomicU64::new(0);
    let done = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for t in 0..producers {
            let (q, mismatches, done) = (&q, &mismatches, &done);
            s.spawn(move || {
                let mut c = q.client();
                let mut rng = Rng64::new(t as u64 + 1);
                for k in 0..requests {
                    let rows = 1 + rng.below(4) as usize;
                    let salt = rng.below(1 << 16) as f32;
                    let tag = t as f32 * 100.0;
                    fill(&mut c, rows, tag, k as f32, salt);
                    let outs = c.eval(rows).expect("served");
                    for (r, o) in outs.iter().enumerate() {
                        let row: Vec<f32> = o.policy.iter().chain(&o.value).chain(&o.aux).copied().collect();
                        for (col, &v) in row.iter().enumerate() {
                            if v != echo(tag + r as f32, k as f32, salt, col) {
                                mismatches.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
        }
        // The driver closes the queue once its producers have registered and left.
        for w in 0..2u64 {
            let (q, served_rows) = (&q, &served_rows);
            s.spawn(move || {
                let mut rng = Rng64::new(100 + w);
                let mut cons = Consumer::new(q, 64);
                loop {
                    let cap = 4 + rng.below(61) as usize;
                    let min_rows = 1 + rng.below(32) as usize;
                    let (p, sc) = (&mut cons.planes[..cap * q.plane_len], &mut cons.scalars[..cap * q.n_scalars]);
                    let b = q.next_batch_into(p, sc, Duration::from_micros(300), min_rows).unwrap();
                    match b.status {
                        BatchStatus::Batch => {
                            assert!(b.n_rows <= cap);
                            assert_eq!(b.rows.iter().map(|&r| r as usize).sum::<usize>(), b.n_rows);
                            if rng.below(4) == 0 {
                                std::thread::sleep(Duration::from_micros(rng.below(300)));
                            }
                            let out = cons.outputs(q, b.n_rows);
                            q.submit(&b.ids, &out).unwrap();
                            served_rows.fetch_add(b.n_rows as u64, Ordering::Relaxed);
                        }
                        BatchStatus::Empty => {}
                        BatchStatus::Finished => return,
                        BatchStatus::Shutdown(m) => panic!("unexpected shutdown {m}"),
                    }
                }
            });
        }
        let (q, done) = (&q, &done);
        s.spawn(move || {
            wait_until(|| done.load(Ordering::Relaxed) == producers, "producers");
            q.close();
        });
    });
    let st = q.stats();
    assert_eq!(mismatches.load(Ordering::Relaxed), 0);
    assert_eq!(st.requests, (producers * requests) as u64);
    assert_eq!(st.rows, served_rows.load(Ordering::Relaxed));
    assert_eq!(st.failed, 0);
    assert_eq!((st.queued, st.in_flight, st.producers), (0, 0, 0));
    assert!(st.batches > 0 && st.hist.iter().sum::<u64>() == st.batches);
}

#[test]
fn fifo_order_and_whole_requests_within_capacity() {
    let q = EvalQueue::new(RADIUS);
    let n = 5;
    let go = Barrier::new(n + 1);
    std::thread::scope(|s| {
        for t in 0..n {
            let (q, go) = (&q, &go);
            s.spawn(move || {
                let mut c = q.client();
                go.wait();
                // Submit strictly in thread order: thread t waits until t requests are queued.
                wait_until(|| q.stats().queued == t, "turn");
                fill(&mut c, 3, t as f32 * 10.0, t as f32, 0.0);
                let outs = c.eval(3).unwrap();
                assert_eq!(outs[2].policy[0], echo(t as f32 * 10.0 + 2.0, t as f32, 0.0, 0));
            });
        }
        go.wait();
        wait_until(|| q.stats().queued == n, "all queued");
        // Capacity 8 rows: two whole 3-row requests, the oldest first.
        let mut cons = Consumer::new(&q, 8);
        let mut order = Vec::new();
        while order.len() < n {
            let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_millis(500), 100).unwrap();
            assert_eq!(b.status, BatchStatus::Batch);
            assert!(b.n_rows <= 8 && b.n_rows.is_multiple_of(3));
            for (k, _) in b.ids.iter().enumerate() {
                order.push(cons.planes[k * 3 * q.plane_len] / 10.0);
            }
            let out = cons.outputs(&q, b.n_rows);
            q.submit(&b.ids, &out).unwrap();
        }
        assert_eq!(order, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    });
}

#[test]
fn shutdown_fails_queued_in_flight_and_later_requests() {
    let q = EvalQueue::new(RADIUS);
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|t| {
                let q = &q;
                s.spawn(move || {
                    let mut c = q.client();
                    fill(&mut c, 2, t as f32, 0.0, 0.0);
                    c.eval(2).map(|_| ())
                })
            })
            .collect();
        wait_until(|| q.stats().queued == 4, "queued");
        // Two requests in flight (taken, never submitted), two still queued.
        let mut cons = Consumer::new(&q, 4);
        let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_millis(100), 1).unwrap();
        assert_eq!(b.ids.len(), 2);
        let t = Instant::now();
        q.shutdown("test stop");
        let r: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(t.elapsed() < Duration::from_secs(5));
        // Submitting the in-flight batch after the shutdown is an error, not a hang.
        assert!(q.submit(&b.ids, &cons.outputs(&q, b.n_rows)).is_err());
        r
    });
    for r in &results {
        assert_eq!(r, &Err(QueueError::Shutdown("test stop".into())));
    }
    let mut cons = Consumer::new(&q, 4);
    let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_secs(5), 1).unwrap();
    assert_eq!(b.status, BatchStatus::Shutdown("test stop".into()));
    // A request after the shutdown fails at once.
    let mut c = q.client();
    assert!(matches!(c.eval(1), Err(QueueError::Shutdown(_))));
    assert_eq!(q.stats().failed, 4);
}

#[test]
fn fail_selected_requests_and_validate_submit() {
    let q = EvalQueue::new(RADIUS);
    std::thread::scope(|s| {
        let a = s.spawn(|| {
            let mut c = q.client();
            fill(&mut c, 1, 1.0, 0.0, 0.0);
            c.eval(1).map(|o| o[0].policy[0])
        });
        let b = s.spawn(|| {
            let mut c = q.client();
            fill(&mut c, 2, 2.0, 0.0, 0.0);
            c.eval(2).map(|o| o[1].policy[0])
        });
        wait_until(|| q.stats().queued == 2, "queued");
        let mut cons = Consumer::new(&q, 8);
        let batch = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_millis(100), 3).unwrap();
        assert_eq!(batch.n_rows, 3);
        let out = cons.outputs(&q, 3);
        // Wrong row count, unknown id, repeated id: errors, nothing delivered.
        assert!(q.submit(&batch.ids, &out[..2 * OUT_WIDTH]).is_err());
        assert!(q.submit(&[batch.ids[0], 999_999], &out).is_err());
        assert!(q.submit(&[batch.ids[0], batch.ids[0]], &out[..2 * OUT_WIDTH]).is_err());
        assert_eq!(q.stats().in_flight, 2);
        // Fail the first request (thread `a` or `b`, whichever came first), serve the other.
        let first_rows = batch.rows[0] as usize;
        assert_eq!(q.fail(&batch.ids[..1], "bad batch"), 1);
        q.submit(&batch.ids[1..], &out[first_rows * OUT_WIDTH..]).unwrap();
        let (ra, rb) = (a.join().unwrap(), b.join().unwrap());
        let (failed, served) = if first_rows == 1 { (ra.map(|_| ()), rb) } else { (rb.map(|_| ()), ra) };
        assert_eq!(failed, Err(QueueError::Failed("bad batch".into())));
        assert!(served.is_ok());
    });
}

#[test]
fn consumer_returns_early_when_nothing_more_can_arrive() {
    let q = EvalQueue::new(RADIUS);
    std::thread::scope(|s| {
        for t in 0..3 {
            let q = &q;
            s.spawn(move || {
                let mut c = q.client();
                fill(&mut c, 4, t as f32, 0.0, 0.0);
                let _ = c.eval(4);
            });
        }
        wait_until(|| q.stats().queued == 3, "queued");
        let mut cons = Consumer::new(&q, 64);
        // min_rows far above what can arrive, long timeout: returns at once with all three.
        let t = Instant::now();
        let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_secs(10), 64).unwrap();
        assert_eq!(b.ids.len(), 3);
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        // Everything is in flight now: an empty batch at once, not after the timeout.
        let t = Instant::now();
        let e = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_secs(10), 1).unwrap();
        assert_eq!(e.status, BatchStatus::Empty);
        assert!(t.elapsed() < Duration::from_secs(2));
        let out = cons.outputs(&q, b.n_rows);
        q.submit(&b.ids, &out).unwrap();
    });
    // Producers gone but not closed: waits for the timeout; closed: finished at once.
    let mut cons = Consumer::new(&q, 8);
    let t = Instant::now();
    let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_millis(60), 1).unwrap();
    assert_eq!(b.status, BatchStatus::Empty);
    assert!(t.elapsed() >= Duration::from_millis(50));
    q.close();
    let t = Instant::now();
    let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_secs(10), 1).unwrap();
    assert_eq!(b.status, BatchStatus::Finished);
    assert!(t.elapsed() < Duration::from_secs(1));
    assert!(q.is_finished());
}

#[test]
fn idle_producer_means_timeout_and_buffer_checks() {
    let q = EvalQueue::new(RADIUS);
    let _idle = q.client();
    let mut cons = Consumer::new(&q, 8);
    let t = Instant::now();
    let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_millis(40), 1).unwrap();
    assert_eq!(b.status, BatchStatus::Empty);
    assert!(t.elapsed() >= Duration::from_millis(35));
    // Buffers smaller than one request, or planes too short for the scalars' rows: errors.
    let (mut p, mut s) = (vec![0.0; 3 * q.plane_len], vec![0.0; 3 * q.n_scalars]);
    assert!(q.next_batch_into(&mut p, &mut s, Duration::ZERO, 1).is_err());
    let (mut p, mut s) = (vec![0.0; 4 * q.plane_len - 1], vec![0.0; 4 * q.n_scalars]);
    assert!(q.next_batch_into(&mut p, &mut s, Duration::ZERO, 1).is_err());
    // Shutdown from another thread wakes a waiting consumer.
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(30));
            q.shutdown("bye");
        });
        let t = Instant::now();
        let b = q.next_batch_into(&mut cons.planes, &mut cons.scalars, Duration::from_secs(10), 1).unwrap();
        assert_eq!(b.status, BatchStatus::Shutdown("bye".into()));
        assert!(t.elapsed() < Duration::from_secs(2));
    });
    assert!(Arc::strong_count(&q) >= 1);
}
