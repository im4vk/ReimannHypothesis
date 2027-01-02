//! zeta_zero_hunter — compute a long list of non-trivial zeros of the Riemann
//! zeta function on the critical line, fast, resumable, and self-checking.
//! Rust port of zeta_zero_hunter.py.
//!
//!     zeta_zero_hunter 1000000                        # first million zeros
//!     zeta_zero_hunter 100000 --start-index 10000000 --text
//!     zeta_zero_hunter 50000000 --workers 8           # run for days; Ctrl-C and rerun to resume
//!
//! Outputs (prefix set by --out, default "zeros"):
//!     zeros.f64    the imaginary parts t_k, as raw little-endian float64 (8 bytes per zero)
//!     zeros.txt    "k t_k" lines, if --text is given
//!     zeros.json   progress / checkpoint / verification log. Rerunning the same command resumes.
//!
//! The file formats, including the checkpoint, are the same as the Python version's.
//!
//! Method (one chunk of Gram points per worker thread):
//!   1. Gram points g_n solve theta(g_n) = n*pi. Z(t) = e^{i theta(t)} zeta(1/2+it) is real,
//!      and at a "good" Gram point (-1)^n Z(g_n) > 0.
//!   2. Between two consecutive good Gram points g_a < g_b there are (almost always) exactly
//!      b - a zeros (Rosser's rule). A single interval needs no search; longer blocks are
//!      sampled at 4, then 32, then 256 points per interval until enough sign changes appear.
//!   3. Every bracket is refined with the Illinois method, all brackets of a chunk at once.
//!   4. Each chunk checks itself: zeros found must equal b - a. Any shortfall is logged.
//!
//! Z(t) uses Euler-Maclaurin below t = 5000 and Riemann-Siegel with two correction terms above.
//!
//! Porting note: NumPy evaluated Z on whole arrays. This port keeps the same batches
//! (`z_batch`), because the Euler-Maclaurin term count depends on the largest t in a batch.
//! That keeps results matching the Python version to rounding level.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use serde::{Deserialize, Serialize};

use zeta_zero_hunter::{process_chunk, ChunkResult, Failure, Tables};

// ------------------------------------------------------------------ checkpoint
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
struct Params {
    count: i64,
    start_index: i64,
    chunk: i64,
    text: bool,
}

#[derive(Serialize, Deserialize, Debug)]
struct State {
    params: Params,
    next_chunk: u64,
    written: i64,
    bin_bytes: u64,
    text_bytes: u64,
    first_index: Option<i64>,
    last_t: Option<f64>,
    failures: Vec<Failure>,
    count_checks_failed: i64,
    seconds: f64,
}

fn save(state: &mut State, fb: &mut File, ft: &mut Option<File>, ckf: &str) -> std::io::Result<()> {
    state.bin_bytes = fb.stream_position()?;
    state.text_bytes = match ft.as_mut() {
        Some(f) => f.stream_position()?,
        None => 0,
    };
    fb.flush()?;
    fb.sync_all()?;
    if let Some(f) = ft.as_mut() {
        f.flush()?;
        f.sync_all()?;
    }
    let tmp = format!("{}.tmp", ckf);
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    fs::write(&tmp, json)?;
    fs::rename(&tmp, ckf)?;
    Ok(())
}

// ------------------------------------------------------------------ formatting helpers
/// 1234567 -> "1,234,567"
fn group(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let len = s.len();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 {
        format!("-{}", out)
    } else {
        out
    }
}

/// like Python's f"{x:,.{dec}f}"
fn group_f(x: f64, dec: usize) -> String {
    let s = format!("{:.*}", dec, x.abs());
    let (ip, fp) = match s.find('.') {
        Some(p) => (s[..p].to_string(), s[p..].to_string()),
        None => (s.clone(), String::new()),
    };
    let len = ip.len();
    let mut out = String::new();
    for (i, ch) in ip.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 && ch.is_ascii_digit() {
            out.push(',');
        }
        out.push(ch);
    }
    let sign = if x < 0.0 && s.chars().any(|c| c.is_ascii_digit() && c != '0') { "-" } else { "" };
    format!("{}{}{}", sign, out, fp)
}

fn die(msg: &str) -> ! {
    eprintln!("{}", msg);
    std::process::exit(1);
}

// ------------------------------------------------------------------ driver
#[derive(Parser)]
#[command(about = "zeta_zero_hunter — compute a long list of non-trivial zeros of the Riemann \
zeta function on the critical line, fast, resumable, and self-checking.")]
struct Args {
    /// number of zeros to compute
    count: i64,
    /// index of the first zero
    #[arg(long, default_value_t = 1)]
    start_index: i64,
    /// output prefix
    #[arg(long, default_value = "zeros")]
    out: String,
    /// worker threads (default: number of CPUs)
    #[arg(long)]
    workers: Option<usize>,
    /// Gram intervals per task
    #[arg(long, default_value_t = 20000)]
    chunk: i64,
    /// also write 'k t' lines to PREFIX.txt
    #[arg(long)]
    text: bool,
    /// ignore an existing checkpoint
    #[arg(long)]
    fresh: bool,
}

fn main() {
    if let Err(e) = run() {
        die(&format!("error: {}", e));
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let workers = args
        .workers
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1);

    let binf = format!("{}.f64", args.out);
    let txtf = format!("{}.txt", args.out);
    let ckf = format!("{}.json", args.out);
    let n_start = (-1i64).max(args.start_index - 2 - 200);
    let params = Params { count: args.count, start_index: args.start_index, chunk: args.chunk, text: args.text };
    let mut state = State {
        params: params.clone(),
        next_chunk: 0,
        written: 0,
        bin_bytes: 0,
        text_bytes: 0,
        first_index: None,
        last_t: None,
        failures: Vec::new(),
        count_checks_failed: 0,
        seconds: 0.0,
    };
    if Path::new(&ckf).exists() && !args.fresh {
        let text = fs::read_to_string(&ckf)?;
        let old: State = serde_json::from_str(&text).unwrap_or_else(|_| {
            die(&format!("{} is not a valid checkpoint; use another --out, or --fresh", ckf))
        });
        if old.params != params {
            die(&format!(
                "{} belongs to a different run; use the same arguments, another --out, or --fresh",
                ckf
            ));
        }
        state = old;
        let lt = state.last_t.map(|t| t.to_string()).unwrap_or_else(|| "None".into());
        println!("Resuming: {} zeros already written, up to t = {}", group(state.written), lt);
    }
    let resuming = state.written > 0;
    let mut paths = vec![binf.clone()];
    if args.text {
        paths.push(txtf.clone());
    }
    for path in &paths {
        if resuming && !Path::new(path).exists() {
            die(&format!("Checkpoint {} exists but {} is missing; rerun with --fresh", ckf, path));
        }
    }
    let open = |path: &str| -> std::io::Result<File> {
        if resuming {
            OpenOptions::new().read(true).write(true).open(path)
        } else {
            OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)
        }
    };
    let mut fb = open(binf.as_str())?;
    fb.set_len(state.bin_bytes)?; // drop any half-written tail
    fb.seek(SeekFrom::Start(state.bin_bytes))?;
    let mut ft: Option<File> = None;
    if args.text {
        let mut f = open(txtf.as_str())?;
        f.set_len(state.text_bytes)?;
        f.seek(SeekFrom::Start(state.text_bytes))?;
        ft = Some(f);
    }

    // Ctrl-C only sets a flag: the main loop notices it, saves, and exits cleanly.
    // A second Ctrl-C is harmless, so it cannot interrupt the save.
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = Arc::clone(&stop);
        ctrlc::set_handler(move || stop.store(true, Ordering::SeqCst))?;
    }

    // worker pool: jobs go out on one channel, results come back on another
    let (job_tx, job_rx) = mpsc::channel::<u64>();
    let job_rx = Arc::new(Mutex::new(job_rx));
    let (res_tx, res_rx) = mpsc::channel::<Result<ChunkResult, String>>();
    let chunk = args.chunk;
    for _ in 0..workers {
        let job_rx = Arc::clone(&job_rx);
        let res_tx = res_tx.clone();
        thread::spawn(move || {
            let mut tab = Tables::new();
            loop {
                let job = {
                    let rx = job_rx.lock().unwrap();
                    rx.recv()
                };
                let c = match job {
                    Ok(c) => c,
                    Err(_) => break,
                };
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    process_chunk(c, n_start, chunk, &mut tab)
                }))
                .map_err(|e| {
                    e.downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| e.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "worker panicked".into())
                });
                let failed = r.is_err();
                if res_tx.send(r).is_err() || failed {
                    break;
                }
            }
        });
    }
    drop(res_tx);

    let t_begin = Instant::now();
    let sec0 = state.seconds;
    let written0 = state.written;
    let mut ready: BTreeMap<u64, ChunkResult> = BTreeMap::new();
    let mut next_dispatch = state.next_chunk;
    let mut interrupted = false;
    let mut fatal: Option<String> = None;

    'outer: while state.written < args.count {
        while next_dispatch < state.next_chunk + 2 * workers as u64 {
            job_tx.send(next_dispatch)?;
            next_dispatch += 1;
        }
        let r = loop {
            if let Some(r) = ready.remove(&state.next_chunk) {
                break r;
            }
            if stop.load(Ordering::SeqCst) {
                interrupted = true;
                break 'outer;
            }
            match res_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(Ok(r)) => {
                    ready.insert(r.chunk, r);
                }
                Ok(Err(msg)) => {
                    fatal = Some(msg);
                    break 'outer;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    fatal = Some("all worker threads stopped".into());
                    break 'outer;
                }
            }
        };

        let k0 = r.b0 + 2; // index of the chunk's first zero
        if r.zeros.len() as i64 != r.expected {
            state.count_checks_failed += 1;
        }
        state.failures.extend(r.failures.iter().cloned());
        let room = (args.count - state.written).max(0) as usize;
        let kept: Vec<(i64, f64)> = r
            .zeros
            .iter()
            .enumerate()
            .map(|(i, &z)| (k0 + i as i64, z))
            .filter(|&(k, _)| k >= args.start_index)
            .take(room)
            .collect();
        if !kept.is_empty() {
            if state.first_index.is_none() {
                state.first_index = Some(kept[0].0);
            }
            let mut buf = Vec::with_capacity(kept.len() * 8);
            for &(_, z) in &kept {
                buf.extend_from_slice(&z.to_le_bytes());
            }
            fb.write_all(&buf)?;
            if let Some(f) = ft.as_mut() {
                let mut s = String::with_capacity(kept.len() * 24);
                for &(k, z) in &kept {
                    s.push_str(&format!("{} {:.9}\n", k, z));
                }
                f.write_all(s.as_bytes())?;
            }
            state.written += kept.len() as i64;
            state.last_t = Some(kept[kept.len() - 1].1);
        }
        state.next_chunk = r.chunk + 1;
        state.seconds = sec0 + t_begin.elapsed().as_secs_f64();
        save(&mut state, &mut fb, &mut ft, &ckf)?;

        let elapsed = t_begin.elapsed().as_secs_f64().max(1e-9);
        let rate = (state.written - written0) as f64 / elapsed;
        let left = (args.count - state.written) as f64 / rate.max(1e-9);
        let ok = if r.zeros.len() as i64 == r.expected {
            "ok".to_string()
        } else {
            format!("MISMATCH ({} of {})", r.zeros.len(), r.expected)
        };
        let lt = state.last_t.map(|t| format!("{:.3}", t)).unwrap_or_else(|| "n/a".into());
        println!(
            "{:>14} / {} zeros   t = {}   {} zeros/s   ETA {} h   count check {}",
            group(state.written),
            group(args.count),
            lt,
            group_f(rate, 0),
            group_f(left / 3600.0, 2),
            ok
        );
    }

    if interrupted {
        println!("\nInterrupted. Progress is saved; rerun the same command to resume.");
    }
    save(&mut state, &mut fb, &mut ft, &ckf)?;
    if let Some(msg) = fatal {
        die(&format!("error in a worker: {} (progress is saved)", msg));
    }
    if state.written >= args.count {
        let first = state.first_index.unwrap_or(0);
        let mut line = format!(
            "Done: zeros #{} to #{} in {}",
            group(first),
            group(first + state.written - 1),
            binf
        );
        if args.text {
            line.push_str(&format!(" and {}", txtf));
        }
        println!("{}", line);
        println!(
            "Chunks whose count check failed: {}, unresolved blocks: {} (details in {})",
            state.count_checks_failed,
            state.failures.len(),
            ckf
        );
    }
    // Returning from main ends the process, which also stops any busy worker threads.
    Ok(())
}
