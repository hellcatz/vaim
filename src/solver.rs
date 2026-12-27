// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Stdin job loop. One process hashes one cpu id.
//! Cpu 0 walks the whole 32-bit counter. Any other id keeps that value in
//! the high byte so several processes can share a block. Every job is hashed
//! as VerusHash 2.3. A solution version below 9 stops the process. A newer
//! version is hashed and submitted as the pool sent it.

use std::io::{self, BufRead, BufReader, Write};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::hash::{self, Hasher, StopFlag};
use crate::job::{self, Job};
use crate::log;
use crate::stratum::AGENT;

const POOLS: usize = 3;

pub struct Options {
    pub cpu: u32,
}

enum Input {
    Line(String),
    Eof,
}

pub fn run_args(args: Vec<String>) -> Result<(), String> {
    match parse_args(args).map_err(|err| log::tag("config", err))? {
        Cli::Help => {
            print_help();
            Ok(())
        }
        Cli::Run(options) => run_solver(options).map_err(|err| log::tag("solver", err)),
    }
}

enum Cli {
    Help,
    Run(Options),
}

fn parse_args<I>(args: I) -> Result<Cli, String>
where
    I: IntoIterator<Item = String>,
{
    let args: Vec<String> = args.into_iter().collect();
    let mut cpu = 0u32;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-h" || arg == "--help" {
            return Ok(Cli::Help);
        }
        if arg == "-c" || arg == "--cpu" {
            i += 1;
            let value = args
                .get(i)
                .ok_or_else(|| log::fail("config", "Missing value for flag=--cpu"))?;
            cpu = parse_u32(value)?;
            i += 1;
            continue;
        }
        if arg == "--no-color" {
            i += 1;
            continue;
        }
        // Older launchers pass these. They do not change this process.
        if arg == "-v" || arg == "--verbose" || arg == "-m" || arg == "--monitor" {
            i += 1;
            continue;
        }
        if arg == "-n" || arg == "--node" || arg == "-a" || arg == "--affinity" {
            if arg == "-n" || arg == "--node" {
                i += 1;
            }
            i += 1;
            continue;
        }
        return Err(log::fail(
            "config",
            format!("Unknown argument arg={arg}; run vaim --solver --help"),
        ));
    }
    Ok(Cli::Run(Options { cpu }))
}

fn parse_u32(value: &str) -> Result<u32, String> {
    value.parse::<u32>().map_err(|_| {
        log::fail(
            "config",
            format!("Invalid number value={value}; pass --cpu with a whole number"),
        )
    })
}

fn help_text() -> String {
    format!(
        "\n\
         {AGENT}\n\
         Usage: vaim --solver [--cpu N]\n\
         \n\
           -h, --help              show this help\n\
           --no-color              plain console text\n\
           --cpu N                 0 walks the whole counter; 1..=254 keep that high byte\n"
    )
}

fn print_help() {
    println!("{}", help_text());
}

/// The reader calls `set` from another thread. `detach` clears the pointer
/// under the same lock before the hasher is freed, so that call cannot
/// touch a freed hasher. The reader is not joined: it blocks on stdin, and
/// a join would keep the process running.
struct ReaderStop {
    flag: Mutex<Option<StopFlag>>,
}

impl ReaderStop {
    fn new(hasher: &Hasher) -> Self {
        Self {
            flag: Mutex::new(Some(StopFlag::from_hasher(hasher))),
        }
    }

    fn set(&self, stop: bool) {
        let guard = self
            .flag
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(flag) = guard.as_ref() {
            flag.set(stop);
        }
    }

    fn detach(&self) {
        let mut guard = self
            .flag
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }
}

struct ReleaseStop<'a>(&'a ReaderStop);

impl Drop for ReleaseStop<'_> {
    fn drop(&mut self) {
        self.0.detach();
    }
}

fn run_solver(options: Options) -> Result<(), String> {
    let mut jobs = [Job::default(), Job::default(), Job::default()];
    let mut hasher = Hasher::new()?;
    let stop = Arc::new(ReaderStop::new(&hasher));
    // Drop clears the stop pointer before `hasher` is freed, including on `?`.
    let _release = ReleaseStop(&stop);
    let incoming = spawn_reader(Arc::clone(&stop));

    // The greeting is the first protocol line.
    {
        let mut ready = io::stdout().lock();
        writeln!(ready, "VAIM ready")
            .map_err(|err| format!("Cannot write the solver protocol: {err}"))?;
        ready
            .flush()
            .map_err(|err| format!("Cannot write the solver protocol: {err}"))?;
    }
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let mut paused = false;
    let mut pool_i = 1usize;
    let mut active_count = 1i32;
    let mut detected = 0i32;
    let mut timed_hashes = 0u64;
    let mut total_shares = 0u64;
    let mut window_start = Instant::now();
    let mut cpu_step = hash::work_size();
    let mut cursors = [
        hash::LockCursor::new(),
        hash::LockCursor::new(),
        hash::LockCursor::new(),
    ];

    loop {
        let job_index = pool_i;
        pool_i += 1;
        if pool_i == POOLS {
            pool_i = 0;
            active_count = detected;
            detected = 0;
            let elapsed = window_start.elapsed();
            if elapsed.as_millis() > 1999 {
                let ms = elapsed.as_millis() as i64;
                if writeln!(
                    out,
                    "status: {active_count} {} {total_shares} {ms}",
                    timed_hashes / 1000
                )
                .is_err()
                {
                    break;
                }
                let _ = out.flush();
                timed_hashes = 0;
                window_start = Instant::now();
            }
        }

        if drain(&incoming, &mut jobs, &mut paused)? {
            break;
        }

        if !jobs[job_index].active {
            if active_count == 0
                && wait_line(
                    &incoming,
                    Duration::from_millis(100),
                    &mut jobs,
                    &mut paused,
                )?
            {
                break;
            }
            continue;
        }

        if paused {
            if wait_line(
                &incoming,
                Duration::from_millis(1000),
                &mut jobs,
                &mut paused,
            )? {
                break;
            }
            continue;
        }

        detected += 1;
        let pool_char = jobs[job_index].pool_char;
        let target = jobs[job_index].target;
        // The reader raises this as soon as a line arrives, including the job
        // just applied. Clear it so this round runs until the next line.
        stop.set(false);
        let mut broken_pipe = false;
        let batch = {
            let job = &mut jobs[job_index];
            let cursor = &mut cursors[job_index];
            hash::mine_round(
                &mut hasher,
                job,
                options.cpu,
                1,
                0,
                cursor,
                cpu_step,
                &target,
                &mut |job, nonce, _hash| {
                    if broken_pipe {
                        return;
                    }
                    let line = job::format_share(job, nonce);
                    if writeln!(out, "{line}").is_err() || out.flush().is_err() {
                        broken_pipe = true;
                        stop.set(true);
                    }
                },
            )?
        };
        if broken_pipe {
            break;
        }
        cpu_step = hash::scale_cpu_step(cpu_step, batch.hashes, batch.micros);
        if pool_char > b'0' {
            timed_hashes += u64::from(batch.hashes);
            total_shares += u64::from(batch.shares);
        }
    }

    let _ = out.flush();
    Ok(())
}

fn spawn_reader(stop: Arc<ReaderStop>) -> Receiver<Input> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let stdin = io::stdin();
        for line in BufReader::new(stdin.lock()).lines() {
            stop.set(true);
            let input = match line {
                Ok(line) => Input::Line(line),
                Err(_) => Input::Eof,
            };
            if tx.send(input).is_err() {
                break;
            }
        }
        stop.set(true);
        let _ = tx.send(Input::Eof);
    });
    rx
}

fn drain(rx: &Receiver<Input>, jobs: &mut [Job; POOLS], paused: &mut bool) -> Result<bool, String> {
    loop {
        match rx.try_recv() {
            Ok(input) => {
                if apply_input(input, jobs, paused)? {
                    return Ok(true);
                }
            }
            Err(mpsc::TryRecvError::Empty) => return Ok(false),
            Err(mpsc::TryRecvError::Disconnected) => return Ok(true),
        }
    }
}

fn wait_line(
    rx: &Receiver<Input>,
    timeout: Duration,
    jobs: &mut [Job; POOLS],
    paused: &mut bool,
) -> Result<bool, String> {
    match rx.recv_timeout(timeout) {
        Ok(input) => apply_input(input, jobs, paused),
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(false),
        Err(mpsc::RecvTimeoutError::Disconnected) => Ok(true),
    }
}

fn apply_input(input: Input, jobs: &mut [Job; POOLS], paused: &mut bool) -> Result<bool, String> {
    let line = match input {
        Input::Eof => return Ok(true),
        Input::Line(line) => line,
    };
    let line = line.trim_end_matches('\r');
    if line.is_empty() {
        return Ok(false);
    }
    if line == "quit" {
        return Ok(true);
    }
    *paused = job::parse_job_line(line, jobs)?;
    Ok(false)
}
