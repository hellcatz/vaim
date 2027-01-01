// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Stratum session, pool dial, and share submit queue.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use rustls::ClientConfig;
use serde_json::Value;

use crate::error::{Error, ErrorKind};
use crate::job;
use crate::log;
use crate::state::{LimitStatus, Shared};
use crate::stratum::{
    Assembler, Effect, PoolEndpoint, Reconnect, Session, SubmitOut, WorkTemplate,
};
use crate::tls::Io;

pub(crate) struct ShareMsg {
    pub(crate) generation: u64,
    pub(crate) job_id: String,
    pub(crate) ntime_hex: String,
    pub(crate) extra_hex: String,
    pub(crate) solution_hex: String,
    /// Meter index of the worker that found this share.
    pub(crate) worker: usize,
    /// Pool the share was hashed for.
    pub(crate) pool: usize,
    /// Digest in hasher order, least significant byte first.
    pub(crate) hash: [u8; 32],
    /// Network target of the job this share was hashed for.
    pub(crate) nbits: u32,
}

pub(crate) struct SessionOpts {
    pub(crate) verbose: bool,
    pub(crate) ping: Option<bool>,
    pub(crate) clean_on_prevhash: bool,
    pub(crate) submit_stale: bool,
    pub(crate) subscribe_extranonce: bool,
    pub(crate) time_limit: Option<u64>,
    pub(crate) shares_limit: Option<u64>,
    pub(crate) started: Instant,
}

/// Shares waiting on the session thread. Matches the sync channel capacity.
pub const SHARE_QUEUE_CAP: usize = 64;

/// Fingerprints kept for one generation. A larger set is not stored.
pub const SENT_SOLUTION_CAP: usize = 4096;

/// Depth of the share channel and whether this full episode was already logged.
pub struct ShareQueue {
    depth: AtomicUsize,
    drop_logged: AtomicBool,
}

/// What the worker should do before it formats another solution.
pub struct ShareAdmit {
    pub format: bool,
    pub stop_batch: bool,
}

impl Default for ShareQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl ShareQueue {
    pub fn new() -> Self {
        Self {
            depth: AtomicUsize::new(0),
            drop_logged: AtomicBool::new(false),
        }
    }

    pub fn is_full(&self) -> bool {
        self.depth.load(Ordering::Relaxed) >= SHARE_QUEUE_CAP
    }

    /// A full queue stops the batch and skips formatting. A free slot does not.
    pub fn admit(&self) -> ShareAdmit {
        if self.is_full() {
            ShareAdmit {
                format: false,
                stop_batch: true,
            }
        } else {
            ShareAdmit {
                format: true,
                stop_batch: false,
            }
        }
    }

    pub fn note_enqueued(&self) {
        self.depth.fetch_add(1, Ordering::Relaxed);
        self.drop_logged.store(false, Ordering::Relaxed);
    }

    pub fn note_dequeued(&self) {
        let mut depth = self.depth.load(Ordering::Relaxed);
        while depth > 0 {
            match self.depth.compare_exchange_weak(
                depth,
                depth - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(current) => depth = current,
            }
        }
    }

    /// True only the first time this full episode should be logged.
    pub fn log_drop_once(&self) -> bool {
        self.drop_logged
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }
}

/// Fixed-size fingerprints of solutions already submitted for one generation.
pub struct SentSolutions {
    generation: u64,
    seen: HashSet<[u8; 16]>,
}

impl Default for SentSolutions {
    fn default() -> Self {
        Self::new()
    }
}

impl SentSolutions {
    pub fn new() -> Self {
        Self {
            generation: 0,
            seen: HashSet::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// True when this solution should be submitted.
    ///
    /// A stored fingerprint is a duplicate. At the cap a new fingerprint is
    /// still submitted and is not stored, so a low-difficulty pool keeps
    /// sending shares while the set stays bounded. A generation change clears it.
    pub fn admit(&mut self, generation: u64, solution: &str) -> bool {
        if self.generation != generation {
            self.seen.clear();
            self.generation = generation;
        }
        let fingerprint = solution_fingerprint(solution);
        if !self.seen.insert(fingerprint) {
            return false;
        }
        if self.seen.len() > SENT_SOLUTION_CAP {
            self.seen.remove(&fingerprint);
            return true;
        }
        true
    }
}

fn solution_fingerprint(solution: &str) -> [u8; 16] {
    let mut mixed_a = 0xcbf2_9ce4_8422_2325u64;
    let mut mixed_b = 0x8422_2325_cbf2_9ce4u64;
    for byte in solution.as_bytes() {
        mixed_a ^= u64::from(*byte);
        mixed_a = mixed_a.wrapping_mul(0x100_0000_01b3);
        mixed_b = mixed_b.wrapping_mul(0x9e37_79b1_85eb_ca87) ^ u64::from(*byte);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&mixed_a.to_le_bytes());
    out[8..].copy_from_slice(&mixed_b.to_le_bytes());
    out
}

pub(crate) fn stopping(shared: &Shared) -> bool {
    if crate::interrupt::requested() {
        shared.shutdown.store(true, Ordering::Relaxed);
    }
    shared.shutdown.load(Ordering::Relaxed)
}

fn worker_field(snap: &crate::state::Snapshot, worker: Option<usize>) -> String {
    let Some(index) = worker else {
        return String::new();
    };
    match snap.solvers.get(index) {
        Some((name, _)) => format!(" worker={name}"),
        None => String::new(),
    }
}

fn endpoint_fields(endpoint: &PoolEndpoint) -> String {
    format!(
        "host={} port={} ssl={}",
        endpoint.host,
        endpoint.port,
        if endpoint.ssl { "yes" } else { "no" }
    )
}

pub(crate) fn session_loop(
    shared: Arc<Shared>,
    rx: Receiver<ShareMsg>,
    connector: Arc<ClientConfig>,
    opts: &SessionOpts,
    share_queue: Arc<ShareQueue>,
) -> Result<(), Error> {
    let mut fails = 0u32;
    let mut fail_pool = usize::MAX;
    let mut redirect_hops = 0u8;
    while !stopping(&shared) {
        while shared.paused.load(Ordering::Relaxed) && !stopping(&shared) {
            thread::sleep(Duration::from_millis(200));
        }
        if stopping(&shared) {
            break;
        }
        if apply_deadlines(&shared, opts) {
            continue;
        }
        shared.disconnect.store(false, Ordering::Relaxed);
        let redirect = shared.take_redirect();
        let from_redirect = redirect.is_some();
        if !from_redirect {
            redirect_hops = 0;
        }
        if let Some(dial) = redirect.as_ref() {
            sleep_ctrl(&shared, dial.wait);
            if stopping(&shared) {
                break;
            }
        }
        let plan = shared.retry_plan();
        let endpoint = match &redirect {
            Some(dial) => dial.endpoint.clone(),
            None => shared.endpoint(),
        };
        let where_ = endpoint_fields(&endpoint);
        log::info("net", &format!("Connecting {where_}"));
        shared.connecting.store(true, Ordering::Relaxed);
        let (io, pool_addrs) = match dial(&endpoint, &connector, plan.connect, &shared) {
            Ok(connected) => {
                fails = 0;
                connected
            }
            Err(err) => {
                shared.mark_disconnected();
                if stopping(&shared) {
                    break;
                }
                let pause = plan.pause_fail;
                log::warn(
                    "net",
                    &format!(
                        "Connection failed {where_} retry_s={}: {err}",
                        pause.as_secs()
                    ),
                );
                if from_redirect {
                    // The configured pool is still next. A dead redirect must
                    // not count as a failure that rotates to another pool.
                    sleep_ctrl(&shared, pause);
                    continue;
                }
                if note_connect_failure(&shared, &mut fails, &mut fail_pool).is_err() {
                    break;
                }
                sleep_ctrl(&shared, pause);
                continue;
            }
        };
        shared.mark_connected();
        let mut redirect = DialRedirect {
            addrs: &pool_addrs,
            hops: &mut redirect_hops,
        };
        let connected = run_connected(
            io,
            &shared,
            &rx,
            &endpoint,
            opts,
            &share_queue,
            &mut redirect,
        );
        shared.mark_disconnected();
        shared.clear_work();
        drain_shares(&rx, &share_queue);
        if let Err(err) = connected {
            if job::is_incompatible_pool(&err) {
                return Err(err);
            }
            log::warn("net", &format!("Connection lost {where_}: {err}"));
        }
        // The pool that sent an old solution version is already disabled.
        // Connect to the pool that was just selected.
        let switched = shared.take_pool_switch();
        if stopping(&shared) || shared.paused.load(Ordering::Relaxed) {
            continue;
        }
        if switched {
            shared.clear_redirect();
            continue;
        }
        if shared.redirect_pending() {
            continue;
        }
        let plan = shared.retry_plan();
        let pause = plan.pause_drop.as_secs();
        log::warn("net", &format!("Retrying {where_} wait_s={pause}"));
        sleep_ctrl(&shared, plan.pause_drop);
    }
    drain_shares(&rx, &share_queue);
    Ok(())
}

enum ShareStep {
    /// The job id is no longer current, so the share is stale.
    Stale,
    /// Same job, but the work generation moved. Do not count it as stale.
    Drop,
    Submit,
}

fn share_step(generation: u64, job_id: &str, current_gen: u64, current_job: &str) -> ShareStep {
    if generation != current_gen || job_id != current_job {
        if job_id != current_job {
            ShareStep::Stale
        } else {
            ShareStep::Drop
        }
    } else {
        ShareStep::Submit
    }
}

/// First time this generation sends `solution`, keep its fingerprint. A repeat
/// is the same proof the pool already has for this job.
fn claim_submit(seen: &mut SentSolutions, generation: u64, solution: &str) -> bool {
    seen.admit(generation, solution)
}

/// A global time limit exits. A pool time limit rotates when another pool is
/// enabled, and exits when this is the only one. True starts the loop over.
fn apply_deadlines(shared: &Shared, opts: &SessionOpts) -> bool {
    if let Some(secs) = opts.time_limit {
        if opts.started.elapsed() >= Duration::from_secs(secs) {
            log::info("main", &format!("Time limit reached seconds={secs}"));
            shared.request_shutdown();
            return true;
        }
    }
    apply_time_limit(shared)
}

fn apply_share_caps(shared: &Shared, global: Option<u64>) -> bool {
    if let Some(limit) = global {
        let snap = shared.snapshot();
        if snap.accepted.saturating_add(snap.rejected) >= limit {
            log::info("main", &format!("Share limit reached shares={limit}"));
            shared.request_shutdown();
            return true;
        }
    }
    match shared.shares_limit_status() {
        LimitStatus::None => false,
        LimitStatus::Exit => {
            log::info("main", "Pool share limit reached");
            shared.request_shutdown();
            true
        }
        LimitStatus::Rotate => {
            log::info("main", "Pool share limit reached; switching pool");
            shared.activate_next(false);
            true
        }
    }
}

fn apply_time_limit(shared: &Shared) -> bool {
    match shared.time_limit_status() {
        LimitStatus::None => false,
        LimitStatus::Exit => {
            shared.request_shutdown();
            true
        }
        LimitStatus::Rotate => {
            shared.activate_next(false);
            true
        }
    }
}

fn sleep_ctrl(shared: &Shared, total: Duration) {
    let started = Instant::now();
    while started.elapsed() < total {
        if stopping(shared)
            || shared.disconnect.load(Ordering::Relaxed)
            || shared.paused.load(Ordering::Relaxed)
        {
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

/// Count a failed connect. `Err` means the process should stop.
fn note_connect_failure(shared: &Shared, fails: &mut u32, fail_pool: &mut usize) -> Result<(), ()> {
    let active = shared.active_index();
    if *fail_pool != active {
        *fail_pool = active;
        *fails = 0;
    }
    *fails = fails.saturating_add(1);
    let plan = shared.retry_plan();
    let exhausted = plan.give_up_after.is_some_and(|limit| *fails >= limit);
    if exhausted {
        *fails = 0;
        if plan.rotate && shared.activate_next(false) {
            log::warn("net", "Retry limit reached; switching pool");
            Ok(())
        } else {
            log::warn("net", "Retry limit reached; stopping");
            shared.request_shutdown();
            Err(())
        }
    } else if plan.give_up_after.is_none() && plan.rotate {
        shared.activate_next(false);
        Ok(())
    } else {
        Ok(())
    }
}

/// Shares written on one pass before the session reads the pool again.
const SHARE_BATCH: usize = 16;

/// One Stratum line, including the newline. A longer line, or this many
/// bytes with no newline, drops the pool session.
const MAX_STRATUM_LINE: usize = 65_536;

/// True when the worker should stop this batch. A full queue is logged once
/// until a later share is accepted.
pub(crate) fn enqueue_share(
    submits: &SyncSender<ShareMsg>,
    shared: &Shared,
    queue: &ShareQueue,
    message: ShareMsg,
) -> bool {
    match submits.try_send(message) {
        Ok(()) => {
            queue.note_enqueued();
            false
        }
        Err(err) => {
            if queue.log_drop_once() {
                let reason = match err {
                    TrySendError::Full(_) => "queue full",
                    TrySendError::Disconnected(_) => "session closed",
                };
                let count = shared.note_dropped_share();
                log::warn(
                    "pool",
                    &format!("Dropped share reason={reason} count={count}"),
                );
            }
            true
        }
    }
}

fn take_share(rx: &Receiver<ShareMsg>, queue: &ShareQueue) -> Result<ShareMsg, TryRecvError> {
    match rx.try_recv() {
        Ok(message) => {
            queue.note_dequeued();
            Ok(message)
        }
        Err(err) => Err(err),
    }
}

fn drain_shares(rx: &Receiver<ShareMsg>, queue: &ShareQueue) {
    while take_share(rx, queue).is_ok() {}
}

/// Addresses of the pool that was dialed, and how many redirects this connection has taken.
struct DialRedirect<'a> {
    addrs: &'a [IpAddr],
    hops: &'a mut u8,
}

fn run_connected(
    mut io: Io,
    shared: &Shared,
    rx: &Receiver<ShareMsg>,
    endpoint: &PoolEndpoint,
    opts: &SessionOpts,
    share_queue: &ShareQueue,
    redirect: &mut DialRedirect<'_>,
) -> Result<(), Error> {
    let pool_index = shared.active_index();
    let resume = shared.session_id_at(pool_index);
    let mut session = Session::with_extranonce(
        &endpoint.wallet,
        &endpoint.password,
        opts.subscribe_extranonce,
    );
    let mut assembler = Assembler::default();
    let mut last_prev: Option<Vec<u8>> = None;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut last_rx = Instant::now();
    let mut last_ping = Instant::now();
    let silence = POOL_SILENCE;
    let mut sent_solutions = SentSolutions::new();
    // Keyed by the JSON-RPC submit id. An accept credits that share, not the
    // oldest one still waiting. The pool index is the one that submitted, so
    // a later switch does not take the accept or reject.
    let mut pending_shares: HashMap<u64, (usize, usize)> = HashMap::new();
    let verbose = opts.verbose;
    send_effect(&mut io, session.start(resume.as_deref()), verbose)?;

    loop {
        if stopping(shared) || shared.disconnect.load(Ordering::Relaxed) {
            return Ok(());
        }
        if apply_deadlines(shared, opts) {
            shared.disconnect.store(true, Ordering::Relaxed);
            return Ok(());
        }
        match read_chunk(&mut io, &mut chunk)? {
            ReadEvent::Data(size) => {
                last_rx = Instant::now();
                buf.extend_from_slice(&chunk[..size]);
                while let Some(pos) = buf.iter().position(|byte| *byte == b'\n') {
                    if pos + 1 > MAX_STRATUM_LINE {
                        log::warn("net", STRATUM_LINE_CAP);
                        return Ok(());
                    }
                    let raw: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&raw);
                    let line = line.trim_end_matches(['\r', '\n']);
                    if line.is_empty() {
                        continue;
                    }
                    if verbose {
                        let shown = log::redact_password(line, &endpoint.password);
                        log::debug("pool", &format!("Recv line={}", log::pool_field(&shown)));
                    }
                    if let Some(height) = crate::stratum::height_from_text(line) {
                        shared.set_height(height);
                    }
                    let effects = session.handle_line(line, shared.hashrate_mhs());
                    if apply_effects(
                        &mut io,
                        &mut assembler,
                        shared,
                        effects,
                        opts,
                        &mut last_prev,
                        &mut pending_shares,
                        pool_index,
                        endpoint,
                        redirect.addrs,
                        redirect.hops,
                    )? {
                        return Ok(());
                    }
                }
                if buf.len() >= MAX_STRATUM_LINE {
                    log::warn("net", STRATUM_LINE_CAP);
                    return Ok(());
                }
            }
            ReadEvent::Timeout => {}
            ReadEvent::Eof => {
                return Err(Error::bare(
                    ErrorKind::Network,
                    "The pool closed the connection",
                ))
            }
        }

        // A full drain would stop reading pool replies, and the 5-second
        // submit timeout would drop a live connection. A short batch still
        // clears a quiet pool faster than one share per read timeout.
        if stopping(shared) || shared.disconnect.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut sent = 0usize;
        while sent < SHARE_BATCH {
            let message = match take_share(rx, share_queue) {
                Ok(message) => message,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Ok(()),
            };
            let step = share_step(
                message.generation,
                &message.job_id,
                shared.generation(),
                &shared.current_job_id(),
            );
            let send = match step {
                ShareStep::Submit => true,
                ShareStep::Drop => false,
                ShareStep::Stale => {
                    if opts.submit_stale {
                        true
                    } else {
                        shared.note_stale(message.pool);
                        false
                    }
                }
            };
            if !send {
                continue;
            }
            if !claim_submit(
                &mut sent_solutions,
                message.generation,
                &message.solution_hex,
            ) {
                log::warn(
                    "pool",
                    &format!(
                        "Skipped duplicate share job={}",
                        log::pool_field(&message.job_id)
                    ),
                );
                continue;
            }
            match session.submit(
                &message.job_id,
                &message.ntime_hex,
                &message.extra_hex,
                &message.solution_hex,
            ) {
                SubmitOut::TimedOut => {
                    log::warn(
                        "pool",
                        "Share response was not received within 5 seconds; disconnecting so the pool can be tried again",
                    );
                    return Ok(());
                }
                SubmitOut::Stopped(err) => {
                    log::error("pool", &err);
                    return Ok(());
                }
                SubmitOut::Send { line, note, id } => {
                    if let Some(_note) = note {
                        log::info(
                            "pool",
                            "Submitting another share before the previous response",
                        );
                    }
                    write_line(&mut io, &line, verbose)?;
                    shared.note_share(message.pool, &message.hash, message.nbits);
                    pending_shares.insert(id, (message.pool, message.worker));
                    sent += 1;
                }
            }
        }

        if last_rx.elapsed() >= silence {
            let secs = silence.as_secs();
            log::warn(
                "net",
                &format!(
                    "No pool data for {secs} seconds; disconnecting so the pool can be tried again"
                ),
            );
            return Ok(());
        }
        if let Some(use_ping) = opts.ping {
            if last_rx.elapsed() > Duration::from_secs(30)
                && last_ping.elapsed() > Duration::from_secs(5)
            {
                send_effect(&mut io, session.keepalive(use_ping), verbose)?;
                last_ping = Instant::now();
            }
        }
    }
}

/// No pool bytes for this long means the socket is dead.
const POOL_SILENCE: Duration = Duration::from_secs(150);

#[expect(
    clippy::too_many_arguments,
    reason = "the session id is stored on the pool that opened this connection"
)]
fn apply_effects(
    io: &mut Io,
    assembler: &mut Assembler,
    shared: &Shared,
    effects: Vec<Effect>,
    opts: &SessionOpts,
    last_prev: &mut Option<Vec<u8>>,
    pending_shares: &mut HashMap<u64, (usize, usize)>,
    pool_index: usize,
    endpoint: &PoolEndpoint,
    pool_addrs: &[IpAddr],
    redirect_hops: &mut u8,
) -> Result<bool, Error> {
    let verbose = opts.verbose;
    for effect in effects {
        match effect {
            Effect::Send(line) => write_line(io, &line, verbose)?,
            Effect::Extranonce(value) => match assembler.set_extranonce(&value) {
                Ok(template) => {
                    log::info(
                        "pool",
                        &format!("Set extra nonce nonce={}", log::pool_field(&value)),
                    );
                    publish(shared, template);
                }
                Err(err) => {
                    refuse_or_warn(shared, err)?;
                    if shared.disconnect.load(Ordering::Relaxed) {
                        return Ok(true);
                    }
                }
            },
            Effect::Target(value) => match assembler.set_target(&value) {
                Ok(template) => {
                    if verbose {
                        log::debug(
                            "pool",
                            &format!("Set share target target={}", log::pool_field(&value)),
                        );
                    }
                    publish(shared, template);
                }
                Err(err) => {
                    refuse_or_warn(shared, err)?;
                    if shared.disconnect.load(Ordering::Relaxed) {
                        return Ok(true);
                    }
                }
            },
            Effect::Notify(notify) => {
                consider_notify(shared, assembler, notify, opts.clean_on_prevhash, last_prev)?;
                if shared.disconnect.load(Ordering::Relaxed) {
                    return Ok(true);
                }
            }
            Effect::Disconnect => return Ok(true),
            Effect::Reconnect(parsed) => {
                note_reconnect(shared, endpoint, parsed, pool_addrs, redirect_hops);
                return Ok(true);
            }
            Effect::Accepted { id, latency_ms } => {
                let Some((pool, worker)) = pending_shares.remove(&id) else {
                    log::warn(
                        "pool",
                        &format!("Accepted share had no pending submit id={id}"),
                    );
                    continue;
                };
                shared.share_result(pool, Some(worker), true, latency_ms);
                let snap = shared.snapshot();
                log::info(
                    "pool",
                    &format!(
                        "Accepted share id={}{} latency_ms={latency_ms}",
                        snap.accepted + snap.rejected,
                        worker_field(&snap, Some(worker))
                    ),
                );
                if apply_share_caps(shared, opts.shares_limit) {
                    return Ok(true);
                }
            }
            Effect::Rejected {
                id,
                latency_ms,
                reason,
            } => {
                let Some((pool, worker)) = pending_shares.remove(&id) else {
                    log::warn(
                        "pool",
                        &format!("Rejected share had no pending submit id={id}"),
                    );
                    continue;
                };
                shared.share_result(pool, Some(worker), false, latency_ms);
                let snap = shared.snapshot();
                log::warn(
                    "pool",
                    &format!(
                        "Rejected share id={}{} latency_ms={latency_ms} reason={}",
                        snap.accepted + snap.rejected,
                        worker_field(&snap, Some(worker)),
                        log::pool_field(&reason)
                    ),
                );
                if apply_share_caps(shared, opts.shares_limit) {
                    return Ok(true);
                }
            }
            Effect::SessionId(id) => shared.set_session_id_at(pool_index, id),
            Effect::Xnsub(accepted) => shared.set_xnsub(accepted),
            Effect::Message(text) => {
                log::info("pool", &format!("Message text={}", log::pool_field(&text)))
            }
            Effect::Info(text) => log::info("pool", &text),
            Effect::Warn(text) => log::warn("pool", &text),
            Effect::Error(text) => {
                log::error("pool", &text);
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn consider_notify(
    shared: &Shared,
    assembler: &mut Assembler,
    mut notify: crate::stratum::Notify,
    clean_on_prevhash: bool,
    last_prev: &mut Option<Vec<u8>>,
) -> Result<(), Error> {
    if clean_on_prevhash {
        notify.clean = crate::stratum::clean_from_prevhash(last_prev.as_deref(), &notify.prev);
        // A repeated block is only a sign that the pool is still there.
        // Leave the job id, header, and solution the workers already have.
        if !notify.clean {
            if let Some(current) = shared.work() {
                log::info(
                    "job",
                    &format!(
                        "Ignored job id={} clean=false current={}",
                        log::pool_field(&notify.job_id),
                        log::pool_field(&current.job_id)
                    ),
                );
                return Ok(());
            }
        }
    }
    let prev_hex = notify.prev.clone();
    match assembler.set_notify(notify) {
        Ok(template) => {
            if clean_on_prevhash {
                match crate::stratum::decode_hex("previous block", &prev_hex) {
                    Ok(bytes) => *last_prev = Some(bytes),
                    Err(_) => *last_prev = None,
                }
            }
            publish(shared, template);
            Ok(())
        }
        Err(err) => refuse_or_warn(shared, err),
    }
}

fn note_reconnect(
    shared: &Shared,
    endpoint: &PoolEndpoint,
    parsed: Result<Reconnect, Error>,
    current: &[IpAddr],
    hops: &mut u8,
) {
    let ask = match parsed {
        Ok(ask) => ask,
        Err(reason) => {
            if shared.pool_trusts() {
                log::warn(
                    "pool",
                    &format!("Pool reconnect rejected; using the configured pool reason={reason}"),
                );
            } else {
                log::warn(
                    "pool",
                    "Pool requested reconnection; ignored invalid redirect because --trust-pool is not enabled",
                );
            }
            return;
        }
    };
    let host_diff = ask
        .host
        .as_ref()
        .is_some_and(|host| !host.eq_ignore_ascii_case(&endpoint.host));
    let port_diff = ask.port.is_some_and(|port| port != endpoint.port);
    let mut next = endpoint.clone();
    if let Some(host) = ask.host {
        next.host = host;
    }
    if let Some(port) = ask.port {
        next.port = port;
    }
    let different = host_diff || port_diff;
    if !shared.pool_trusts() {
        if different {
            log::warn(
                "pool",
                &format!(
                    "Pool requested reconnection; ignored redirect host={} port={} because --trust-pool is not enabled",
                    next.host, next.port
                ),
            );
        } else {
            log::warn("pool", "Pool requested reconnection");
        }
        return;
    }
    if !different && ask.wait_secs == 0 {
        log::warn("pool", "Pool requested reconnection");
        return;
    }
    if *hops >= crate::stratum::REDIRECT_HOP_CAP {
        log::warn("pool", "Pool redirect rejected; redirect limit reached");
        return;
    }
    let resolved = match resolve_timed(&next.host, next.port) {
        Ok(addrs) => addrs,
        Err(err) => {
            log::warn(
                "pool",
                &format!("Pool redirect rejected; DNS failed: {err}"),
            );
            return;
        }
    };
    let allowed = !resolved.is_empty()
        && resolved
            .iter()
            .all(|addr| crate::stratum::redirect_address_allowed(current, addr.ip()));
    if !allowed {
        log::warn(
            "pool",
            &format!(
                "Pool redirect rejected host={} port={}; the address is loopback, private, link-local, or unspecified",
                next.host, next.port
            ),
        );
        return;
    }
    *hops = hops.saturating_add(1);
    let ssl = if next.ssl { "yes" } else { "no" };
    log::info(
        "pool",
        &format!(
            "Pool redirect host={} port={} wait_s={} ssl={ssl}",
            next.host, next.port, ask.wait_secs
        ),
    );
    shared.set_redirect(next, Duration::from_secs(ask.wait_secs));
}

/// A solution version below 9 disables this pool. Another enabled pool is
/// mined next. The last enabled pool stops the process. Any other job error
/// is logged and the session keeps the work it already has.
fn refuse_or_warn(shared: &Shared, err: Error) -> Result<(), Error> {
    if job::is_incompatible_pool(&err) {
        let message = err.message();
        if shared.retire_active() {
            log::warn("job", message);
            log::warn("net", "Switching pool");
            Ok(())
        } else {
            shared.request_shutdown();
            Err(err)
        }
    } else {
        log::warn("job", &format!("Ignored job: {}", err.message()));
        Ok(())
    }
}

fn net_io(err: impl ToString) -> Error {
    Error::bare(ErrorKind::Network, err.to_string())
}

fn publish(shared: &Shared, template: Option<WorkTemplate>) {
    let Some(template) = template else {
        return;
    };
    let prefix: String = template.pool_solution_hex.chars().take(2).collect();
    log::info(
        "job",
        &format!(
            "Set job id={} solution={prefix} clean={}",
            log::pool_field(&template.job_id),
            template.clean
        ),
    );
    shared.note_job(&template);
    shared.publish(template);
}

fn send_effect(io: &mut Io, effect: Effect, verbose: bool) -> Result<(), Error> {
    if let Effect::Send(line) = effect {
        write_line(io, &line, verbose)?;
    }
    Ok(())
}

const STRATUM_LINE_CAP: &str =
    "Stratum line reached 65536 bytes; disconnecting so the pool can be tried again";

fn write_line(io: &mut Io, line: &str, verbose: bool) -> Result<(), Error> {
    if verbose {
        log::debug("pool", &send_log_text(line));
    }
    io.write_all(line.as_bytes()).map_err(net_io)?;
    io.write_all(b"\n").map_err(net_io)?;
    io.flush().map_err(net_io)
}

/// `mining.authorize` carries the pool password. Log the method and id only.
fn send_log_text(line: &str) -> String {
    if line.contains("\"mining.authorize\"") {
        let id = serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|value| value.get("id").map(ToString::to_string))
            .unwrap_or_else(|| "?".to_string());
        return format!("Send method=mining.authorize id={id}");
    }
    format!("Send line={}", log::pool_field(line))
}

enum ReadEvent {
    Data(usize),
    Timeout,
    Eof,
}

fn read_chunk(io: &mut Io, chunk: &mut [u8]) -> Result<ReadEvent, Error> {
    match io.read(chunk) {
        Ok(0) => Ok(ReadEvent::Eof),
        Ok(size) => Ok(ReadEvent::Data(size)),
        Err(err)
            if err.kind() == std::io::ErrorKind::WouldBlock
                || err.kind() == std::io::ErrorKind::TimedOut =>
        {
            Ok(ReadEvent::Timeout)
        }
        Err(err) => Err(net_io(err)),
    }
}

fn set_keepalive(tcp: &TcpStream) -> Result<(), Error> {
    let on: libc::c_int = 1;
    // SAFETY: the socket is this live TcpStream. `on` is a local c_int and
    // the option length is the size of that int.
    let rc = unsafe {
        #[cfg(unix)]
        {
            libc::setsockopt(
                tcp.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_KEEPALIVE,
                &on as *const libc::c_int as *const libc::c_void,
                size_of_val(&on) as libc::socklen_t,
            )
        }
        #[cfg(windows)]
        {
            // Winsock values. The Windows libc crate does not export them.
            const SOL_SOCKET: libc::c_int = 0xffff;
            const SO_KEEPALIVE: libc::c_int = 0x0008;
            libc::setsockopt(
                tcp.as_raw_socket() as libc::SOCKET,
                SOL_SOCKET,
                SO_KEEPALIVE,
                &on as *const libc::c_int as *const libc::c_char,
                size_of_val(&on) as libc::c_int,
            )
        }
    };
    if rc != 0 {
        return Err(net_io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// One DNS lookup. A helper thread resolves the name. This thread waits at
/// most 10 seconds and then continues. The helper finishes on its own.
const DNS_TIMEOUT: Duration = Duration::from_secs(10);

fn resolve_timed(host: &str, port: u16) -> Result<Vec<SocketAddr>, Error> {
    let (tx, rx) = std::sync::mpsc::channel();
    let owned = host.to_string();
    thread::Builder::new()
        .name("dns".to_string())
        .spawn(move || {
            let found = (owned.as_str(), port)
                .to_socket_addrs()
                .map(|iter| iter.collect::<Vec<_>>());
            let _ = tx.send(found);
        })
        .map_err(|err| net_io(format!("Cannot start a DNS lookup: {err}")))?;
    match rx.recv_timeout(DNS_TIMEOUT) {
        Ok(Ok(addrs)) => Ok(addrs),
        Ok(Err(err)) => Err(net_io(err)),
        Err(_) => Err(net_io(format!("DNS lookup timed out host={host}"))),
    }
}

/// Addresses that describe the pool, not the proxy. A name that also has a
/// global address is treated as global, so a private record cannot widen it.
fn pool_kind_addresses(host: &str, port: u16) -> Vec<IpAddr> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return vec![ip];
    }
    let Ok(addrs) = resolve_timed(host, port) else {
        return Vec::new();
    };
    let ips: Vec<IpAddr> = addrs.into_iter().map(|addr| addr.ip()).collect();
    if ips
        .iter()
        .any(|addr| crate::stratum::redirect_address_allowed(&[], *addr))
        && ips
            .iter()
            .any(|addr| !crate::stratum::redirect_address_allowed(&[], *addr))
    {
        // Mixed global and local. Keep a global address so a local redirect is refused.
        return ips
            .into_iter()
            .filter(|addr| crate::stratum::redirect_address_allowed(&[], *addr))
            .collect();
    }
    ips
}

fn dial(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    shared: &Shared,
) -> Result<(Io, Vec<IpAddr>), Error> {
    if let Some(proxy) = shared.active_proxy() {
        let (io, _) = dial_proxy(endpoint, connector, timeout, &proxy, shared)?;
        return Ok((io, pool_kind_addresses(&endpoint.host, endpoint.port)));
    }
    let (io, addr) = dial_direct(endpoint, connector, timeout, shared)?;
    Ok((io, vec![addr.ip()]))
}

fn dial_resolved(
    host: &str,
    port: u16,
    shared: &Shared,
    mut connect: impl FnMut(&SocketAddr) -> Result<Io, Error>,
) -> Result<(Io, SocketAddr), Error> {
    let addrs = resolve_timed(host, port)?;
    let mut last = Error::bare(ErrorKind::Network, format!("no address for {host}"));
    let mut tried = false;
    for addr in addrs {
        tried = true;
        match connect(&addr) {
            Ok(io) => return Ok((io, addr)),
            Err(err) => last = err,
        }
        if stopping(shared) {
            return Err(last);
        }
    }
    if !tried {
        return Err(Error::bare(
            ErrorKind::Network,
            format!("no address for {host}"),
        ));
    }
    Err(last)
}

fn dial_direct(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    shared: &Shared,
) -> Result<(Io, SocketAddr), Error> {
    dial_resolved(&endpoint.host, endpoint.port, shared, |addr| {
        dial_addr(endpoint, connector, timeout, addr, shared)
    })
}

/// Resolve the proxy, then ask it to reach the pool. The pool name is not looked up here.
fn dial_proxy(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    proxy: &crate::socks::Proxy,
    shared: &Shared,
) -> Result<(Io, SocketAddr), Error> {
    dial_resolved(&proxy.host, proxy.port, shared, |addr| {
        dial_proxy_addr(endpoint, connector, timeout, addr, proxy, shared)
    })
}

fn dial_addr(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    addr: &SocketAddr,
    shared: &Shared,
) -> Result<Io, Error> {
    let tcp = TcpStream::connect_timeout(addr, timeout).map_err(net_io)?;
    prepare_tcp(&tcp, timeout)?;
    into_io(endpoint, connector, tcp, shared)
}

fn dial_proxy_addr(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    addr: &SocketAddr,
    proxy: &crate::socks::Proxy,
    shared: &Shared,
) -> Result<Io, Error> {
    let mut tcp = TcpStream::connect_timeout(addr, timeout).map_err(net_io)?;
    prepare_tcp(&tcp, timeout)?;
    crate::socks::handshake(&mut tcp, proxy, &endpoint.host, endpoint.port, || {
        stopping(shared)
    })?;
    into_io(endpoint, connector, tcp, shared)
}

fn prepare_tcp(tcp: &TcpStream, timeout: Duration) -> Result<(), Error> {
    tcp.set_nodelay(true).map_err(net_io)?;
    set_keepalive(tcp)?;
    // Bound the handshake by the connect timeout, and let a later write fail
    // instead of blocking the session thread.
    tcp.set_read_timeout(Some(timeout)).map_err(net_io)?;
    tcp.set_write_timeout(Some(timeout)).map_err(net_io)?;
    Ok(())
}

fn into_io(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    tcp: TcpStream,
    shared: &Shared,
) -> Result<Io, Error> {
    if endpoint.ssl {
        let mut tls =
            crate::tls::tls_handshake(Arc::clone(connector), &endpoint.host, tcp, || {
                stopping(shared)
            })?;
        tls.get_mut()
            .set_read_timeout(Some(Duration::from_millis(500)))
            .map_err(net_io)?;
        Ok(Io::Tls(Box::new(tls)))
    } else {
        tcp.set_read_timeout(Some(Duration::from_millis(500)))
            .map_err(net_io)?;
        Ok(Io::Tcp(tcp))
    }
}
