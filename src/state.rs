// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Shared miner state. Workers, the pool loop, and the control API all read it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Trailing window for the "now" rate. Lifetime averages stay beside it.
const RECENT_WINDOW: Duration = Duration::from_secs(10);
/// About one second of hash-loop time, in microseconds. A round that does
/// not hash is not stored, so the last pace stays visible. A short GPU round
/// still counts.
const HASH_WINDOW_US: u64 = 1_000_000;

use crate::hash::StopFlag;
use crate::socks::Proxy;
use crate::stratum::{PoolEndpoint, WorkTemplate};

struct Sample {
    at: Instant,
    hashes: u64,
}

struct HashSpan {
    hashes: u64,
    micros: u64,
}

pub struct WorkerMeter {
    pub hashes: u64,
    /// Wall time for this worker, in microseconds.
    pub micros: u64,
    /// Shares this worker found that the pool accepted.
    pub accepted: u64,
    recent: VecDeque<Sample>,
    hashing: VecDeque<HashSpan>,
    /// Highest hash-loop pace, in MH/s, since the last status report.
    /// A new span updates it. A control snapshot does not read or clear it.
    interval_peak: f64,
}

pub struct Stats {
    pub workers: Vec<WorkerMeter>,
    /// Highest sum of worker hash-loop paces since the last status report.
    interval_total: f64,
}

/// Interval peaks for one status report. `workers` matches solver order.
pub struct StatusPeaks {
    pub total: f64,
    pub workers: Vec<f64>,
}

/// One configured pool. `time_limit_secs` is absent when the pool has no limit.
#[derive(Clone)]
pub struct PoolSpec {
    pub endpoint: PoolEndpoint,
    pub name: String,
    pub disabled: bool,
    pub time_limit_secs: Option<u64>,
    /// Accepted plus rejected shares before this pool rotates or the process exits.
    pub shares_limit: Option<u64>,
    /// Follow `client.reconnect` to another host or port for the next dial only.
    pub trust_pool: bool,
    /// SOCKS5 proxy for this pool. Absent dials the pool directly.
    pub proxy: Option<Proxy>,
}

/// The list refuses an entry past this. A longer file or `seturl` fails
/// instead of wrapping onto an earlier pool.
pub const POOL_CAP: usize = 64;

struct PoolSlot {
    endpoint: PoolEndpoint,
    name: String,
    disabled: bool,
    time_limit: Option<Duration>,
    shares_limit: Option<u64>,
    selected_at: Option<Instant>,
    accepted: u64,
    rejected: u64,
    solved: u64,
    stale: u64,
    best: f64,
    disconnects: u64,
    wait_secs: u64,
    wait_open: Option<Instant>,
    last_share: Option<Instant>,
    work_since: Option<Instant>,
    uptime_held: u64,
    share_diff: f64,
    net_diff: f64,
    height: u64,
    job_id: String,
    extranonce: String,
    latency_ms: i64,
    xnsub: bool,
    /// Last mining.subscribe session id. Memory only. A new slot starts
    /// empty, so seturl does not carry another pool's id.
    session_id: Option<String>,
    trust_pool: bool,
    proxy: Option<Proxy>,
}

/// The next dial only. The configured pool URL stays in the slot.
pub struct RedirectDial {
    pub endpoint: PoolEndpoint,
    pub wait: Duration,
}

/// One pool as the control socket prints it.
#[derive(Clone)]
pub struct PoolView {
    pub name: String,
    pub url: String,
    pub wallet: String,
    pub solved: u64,
    pub accepted: u64,
    pub rejected: u64,
    pub stale: u64,
    pub height: u64,
    pub job_id: String,
    pub share_diff: f64,
    pub net_diff: f64,
    pub best: f64,
    pub extranonce: String,
    pub latency_ms: i64,
    pub disconnects: u64,
    pub wait_secs: u64,
    pub uptime: u64,
    pub last_share_secs: u64,
}

pub struct RetryPlan {
    pub connect: Duration,
    pub pause_fail: Duration,
    pub pause_drop: Duration,
    /// A failed dial moves to the next pool that is not disabled.
    pub rotate: bool,
    /// Failed connects to retry on this pool. The next failure switches, or
    /// stops when this is the only pool. Absent means the count never fires.
    pub give_up_after: Option<u32>,
}

/// How many failed connects a pool gets before the next pool, or before exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GiveUp {
    /// One pool keeps trying. Several pools retry once, then switch.
    Default,
    /// `-r -1`. The count never stops the process. Several pools still
    /// move to the next pool after each failed connect.
    Forever,
    /// `-r N`. Retry this many failed connects, then switch or stop.
    After(u32),
}

pub enum LimitStatus {
    None,
    Rotate,
    Exit,
}

pub struct Snapshot {
    pub total_accepted: u64,
    pub total_mhs: f64,
    pub total_mhs_now: f64,
    pub uptime: u64,
    pub time: u64,
    pub solvers: Vec<(String, f64)>,
    pub solvers_now: Vec<(String, f64)>,
    /// Accepted shares for each worker, in the same order as `solvers`.
    pub solvers_accepted: Vec<u64>,
    pub accepted: u64,
    pub rejected: u64,
    /// Pool sessions that dropped after a connect.
    pub disconnects: u64,
    /// Seconds since this pool first produced work. A disconnect leaves it.
    pub pool_uptime: u64,
    /// Seconds since the last share result on the active pool.
    /// Process uptime until the first one. Zero means a result just landed.
    pub last_share_secs: u64,
    /// Index of the pool the session is using.
    pub active_pool: usize,
    pub pool_views: Vec<PoolView>,
    /// Latest CPU, GPU, and worker sensors. Fields are null when unread.
    pub sensors: crate::telemetry::SensorReport,
}

/// No thermal hold.
pub(crate) const THERMAL_NONE: u8 = 0;
/// The CPU temperature limit is holding this worker.
pub(crate) const THERMAL_CPU: u8 = 1;
/// The GPU temperature limit is holding this worker.
pub(crate) const THERMAL_GPU: u8 = 2;

struct WorkerHold {
    api: AtomicBool,
    thermal: AtomicU8,
}

impl WorkerHold {
    fn new() -> Self {
        Self {
            api: AtomicBool::new(false),
            thermal: AtomicU8::new(THERMAL_NONE),
        }
    }
}

pub struct Shared {
    work: Mutex<Option<Arc<WorkTemplate>>>,
    generation: AtomicU64,
    pub paused: AtomicBool,
    pub shutdown: AtomicBool,
    pub disconnect: AtomicBool,
    /// Set when the active pool was disabled and another pool was selected.
    /// The session loop consumes this and connects to that pool.
    pool_switched: AtomicBool,
    pub connected: AtomicBool,
    pub connecting: AtomicBool,
    pools: Mutex<Vec<PoolSlot>>,
    active: AtomicUsize,
    /// Pool index that `mark_connected` attached. Disconnects count there.
    connected_pool: AtomicUsize,
    stops: Mutex<Vec<StopFlag>>,
    stats: Mutex<Stats>,
    /// Meter names for GPU workers, in worker order. They occupy the tail of
    /// the worker list. Empty means every worker is a CPU.
    gpu_names: Vec<String>,
    worker_count: usize,
    /// API and thermal holds. The hash loop loads these and does not take a lock.
    holds: Vec<WorkerHold>,
    /// Latest sensor snapshot. Hash threads do not take this lock.
    sensors: Mutex<crate::telemetry::SensorReport>,
    start: Instant,
    connect_one: Duration,
    connect_many: Duration,
    pause_one: Duration,
    pause_many: Duration,
    give_up: GiveUp,
    /// Shares `try_send` did not queue. The pool loop was behind, or it had exited.
    dropped_shares: AtomicU64,
    /// Pools added with seturl use this. A pool object can still override it.
    trust_default: AtomicBool,
    /// Pools added with seturl use this, not another pool's override.
    proxy_default: Mutex<Option<Proxy>>,
    /// One pending dial. Taken when that dial starts.
    redirect: Mutex<Option<RedirectDial>>,
}

impl Shared {
    pub fn with_pools(specs: Vec<PoolSpec>, workers: usize, gpu_names: &[&str]) -> Self {
        let mut slots: Vec<PoolSlot> = specs.into_iter().map(fresh_slot).collect();
        let active = slots.iter().position(|slot| !slot.disabled).unwrap_or(0);
        let now = Instant::now();
        if let Some(slot) = slots.get_mut(active) {
            slot.selected_at = Some(now);
            slot.wait_open = Some(now);
        }
        Self {
            work: Mutex::new(None),
            generation: AtomicU64::new(0),
            paused: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            disconnect: AtomicBool::new(false),
            pool_switched: AtomicBool::new(false),
            connected: AtomicBool::new(false),
            connecting: AtomicBool::new(false),
            pools: Mutex::new(slots),
            active: AtomicUsize::new(active),
            connected_pool: AtomicUsize::new(active),
            stops: Mutex::new(Vec::new()),
            gpu_names: gpu_names.iter().map(|name| (*name).to_string()).collect(),
            worker_count: workers,
            holds: (0..workers).map(|_| WorkerHold::new()).collect(),
            sensors: Mutex::new(crate::telemetry::SensorReport::default()),
            stats: Mutex::new(Stats {
                workers: (0..workers)
                    .map(|_| WorkerMeter {
                        hashes: 0,
                        micros: 0,
                        accepted: 0,
                        recent: VecDeque::new(),
                        hashing: VecDeque::new(),
                        interval_peak: 0.0,
                    })
                    .collect(),
                interval_total: 0.0,
            }),
            start: Instant::now(),
            connect_one: Duration::from_secs(300),
            connect_many: Duration::from_secs(60),
            pause_one: Duration::from_secs(30),
            pause_many: Duration::from_secs(5),
            give_up: GiveUp::Default,
            dropped_shares: AtomicU64::new(0),
            trust_default: AtomicBool::new(false),
            proxy_default: Mutex::new(None),
            redirect: Mutex::new(None),
        }
    }

    /// New pools from seturl follow the global proxy, not another pool's override.
    pub fn set_proxy_default(&self, proxy: Option<Proxy>) {
        *self.proxy_default.lock().expect("proxy") = proxy;
    }

    /// Proxy for the pool the session is dialing. A redirect keeps this proxy.
    pub fn active_proxy(&self) -> Option<Proxy> {
        let pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        pools.get(active).and_then(|slot| slot.proxy.clone())
    }

    /// New pools from seturl follow the global switch, not another pool's override.
    pub fn set_trust_default(&self, enabled: bool) {
        self.trust_default.store(enabled, Ordering::Relaxed);
    }

    /// The active pool follows a pool-supplied host and port.
    pub fn pool_trusts(&self) -> bool {
        let pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        pools.get(active).is_some_and(|slot| slot.trust_pool)
    }

    pub fn set_redirect(&self, endpoint: PoolEndpoint, wait: Duration) {
        *self.redirect.lock().expect("redirect") = Some(RedirectDial { endpoint, wait });
    }

    pub fn take_redirect(&self) -> Option<RedirectDial> {
        self.redirect.lock().expect("redirect").take()
    }

    pub fn redirect_pending(&self) -> bool {
        self.redirect.lock().expect("redirect").is_some()
    }

    pub fn clear_redirect(&self) {
        *self.redirect.lock().expect("redirect") = None;
    }

    /// One share did not fit on the session queue. The count is the total so far.
    pub fn note_dropped_share(&self) -> u64 {
        self.dropped_shares.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Replace the connect timeout, the pause, or the retry cap.
    /// `None` keeps the default for that field. A set timeout or pause applies
    /// to one pool and to several pools, so an explicit value is not shortened.
    pub fn tune_retry(
        &mut self,
        connect: Option<Duration>,
        pause: Option<Duration>,
        give_up: GiveUp,
    ) {
        if let Some(connect) = connect {
            self.connect_one = connect;
            self.connect_many = connect;
        }
        if let Some(pause) = pause {
            self.pause_one = pause;
            self.pause_many = pause;
        }
        self.give_up = give_up;
    }

    pub fn endpoint(&self) -> PoolEndpoint {
        let pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        pools
            .get(active)
            .or_else(|| pools.first())
            .map(|slot| slot.endpoint.clone())
            .unwrap_or(PoolEndpoint {
                host: String::new(),
                port: 0,
                ssl: false,
                wallet: String::new(),
                password: String::new(),
            })
    }

    pub fn active_index(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }

    /// Session id stored for pool `index`. Empty text is not stored.
    pub fn session_id_at(&self, index: usize) -> Option<String> {
        self.pools
            .lock()
            .expect("pools")
            .get(index)
            .and_then(|slot| slot.session_id.clone())
    }

    pub fn set_session_id_at(&self, index: usize, id: Option<String>) {
        let id = id.filter(|text| !text.is_empty());
        let mut pools = self.pools.lock().expect("pools");
        if let Some(slot) = pools.get_mut(index) {
            slot.session_id = id;
        }
    }

    /// Append a pool and switch to it. False when the list is already full.
    pub fn append_pool(&self, endpoint: PoolEndpoint) -> bool {
        let proxy = self.proxy_default.lock().expect("proxy").clone();
        let index = {
            let mut pools = self.pools.lock().expect("pools");
            if pools.len() >= POOL_CAP {
                return false;
            }
            let trust_pool = self.trust_default.load(Ordering::Relaxed);
            pools.push(fresh_slot(PoolSpec {
                endpoint,
                name: String::new(),
                disabled: false,
                time_limit_secs: None,
                shares_limit: None,
                trust_pool,
                proxy,
            }));
            pools.len() - 1
        };
        self.activate(index, true)
    }

    /// Select `index` when it exists and is not disabled.
    /// The current index returns true and changes nothing.
    /// A real switch resets that pool's uptime and drops the socket when
    /// `interrupt` is set.
    pub fn activate(&self, index: usize, interrupt: bool) -> bool {
        let now = Instant::now();
        let switched = {
            let mut pools = self.pools.lock().expect("pools");
            if index >= pools.len() || pools[index].disabled {
                return false;
            }
            let current = self.active.load(Ordering::Relaxed);
            if index == current {
                return true;
            }
            if let Some(slot) = pools.get_mut(current) {
                freeze_slot(slot, now);
            }
            if let Some(slot) = pools.get_mut(index) {
                arrive_slot(slot, now);
            }
            self.active.store(index, Ordering::Relaxed);
            true
        };
        if !switched {
            return false;
        }
        self.clear_work();
        if interrupt {
            self.disconnect.store(true, Ordering::Relaxed);
        }
        true
    }

    /// Move to the next pool that is not disabled. False when this is the only one.
    pub fn rotate(&self) -> bool {
        self.activate_next(true)
    }

    pub fn activate_next(&self, interrupt: bool) -> bool {
        let next = {
            let pools = self.pools.lock().expect("pools");
            let current = self.active.load(Ordering::Relaxed);
            next_enabled(&pools, current)
        };
        match next {
            Some(index) => self.activate(index, interrupt),
            None => false,
        }
    }

    /// Disable the active pool. When another enabled pool exists, select it
    /// and remember the switch so the session connects there. False when this
    /// was the only enabled pool. That pool stays disabled, and the caller
    /// stops the process.
    pub fn retire_active(&self) -> bool {
        let now = Instant::now();
        let switched = {
            let mut pools = self.pools.lock().expect("pools");
            let current = self.active.load(Ordering::Relaxed);
            if let Some(slot) = pools.get_mut(current) {
                slot.disabled = true;
                freeze_slot(slot, now);
            }
            let Some(index) = next_enabled(&pools, current) else {
                return false;
            };
            if let Some(slot) = pools.get_mut(index) {
                arrive_slot(slot, now);
            }
            self.active.store(index, Ordering::Relaxed);
            true
        };
        self.pool_switched.store(true, Ordering::Relaxed);
        self.clear_work();
        self.disconnect.store(true, Ordering::Relaxed);
        switched
    }

    /// True once after `retire_active` selects another pool.
    pub fn take_pool_switch(&self) -> bool {
        self.pool_switched.swap(false, Ordering::Relaxed)
    }

    pub fn retry_plan(&self) -> RetryPlan {
        let enabled = self
            .pools
            .lock()
            .expect("pools")
            .iter()
            .filter(|slot| !slot.disabled)
            .count();
        let (connect, pause, give_up_after) = if enabled > 1 {
            let give_up_after = match self.give_up {
                GiveUp::Default => Some(1),
                GiveUp::Forever => None,
                GiveUp::After(limit) => Some(limit),
            };
            (self.connect_many, self.pause_many, give_up_after)
        } else {
            let give_up_after = match self.give_up {
                GiveUp::Default | GiveUp::Forever => None,
                GiveUp::After(limit) => Some(limit),
            };
            (self.connect_one, self.pause_one, give_up_after)
        };
        RetryPlan {
            connect,
            pause_fail: pause,
            pause_drop: pause,
            rotate: enabled > 1,
            give_up_after,
        }
    }

    /// The active pool's share cap. Several enabled pools rotate. One exits.
    pub fn shares_limit_status(&self) -> LimitStatus {
        let pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        let Some(slot) = pools.get(active) else {
            return LimitStatus::None;
        };
        let Some(limit) = slot.shares_limit else {
            return LimitStatus::None;
        };
        if slot.accepted.saturating_add(slot.rejected) < limit {
            return LimitStatus::None;
        }
        let enabled = pools.iter().filter(|slot| !slot.disabled).count();
        if enabled > 1 {
            LimitStatus::Rotate
        } else {
            LimitStatus::Exit
        }
    }

    pub fn time_limit_status(&self) -> LimitStatus {
        let pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        let Some(slot) = pools.get(active) else {
            return LimitStatus::None;
        };
        let (Some(limit), Some(since)) = (slot.time_limit, slot.selected_at) else {
            return LimitStatus::None;
        };
        if since.elapsed() < limit {
            return LimitStatus::None;
        }
        let enabled = pools.iter().filter(|slot| !slot.disabled).count();
        if enabled > 1 {
            LimitStatus::Rotate
        } else {
            LimitStatus::Exit
        }
    }

    /// Record a published job on the active pool. The first job starts uptime
    /// and ends the current wait.
    pub fn note_job(&self, template: &WorkTemplate) {
        let share = crate::stratum::difficulty_of_target_hex(&template.target_hex);
        let net = crate::stratum::compact_difficulty(template.nbits);
        let mut pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        let Some(slot) = pools.get_mut(active) else {
            return;
        };
        slot.job_id = template.job_id.clone();
        slot.extranonce = template.extranonce.clone();
        slot.share_diff = if share.is_finite() { share } else { 0.0 };
        slot.net_diff = if net.is_finite() { net } else { 0.0 };
        let now = Instant::now();
        if slot.work_since.is_none() {
            slot.work_since = Some(now);
        }
        if let Some(open) = slot.wait_open.take() {
            slot.wait_secs = slot
                .wait_secs
                .saturating_add(now.saturating_duration_since(open).as_secs());
        }
    }

    /// A submitted share. `solved` counts a hash under the network target,
    /// including one the pool later rejects. `best` is the highest share
    /// difficulty seen on that pool. `nbits` is the job the share was
    /// hashed for, not whatever job is current when the share is sent.
    pub fn note_share(&self, pool: usize, hash: &[u8; 32], nbits: u32) {
        let solved = crate::stratum::hash_meets_nbits(hash, nbits);
        let diff = crate::stratum::hash_difficulty(hash);
        let mut pools = self.pools.lock().expect("pools");
        let Some(slot) = pools.get_mut(pool) else {
            return;
        };
        if solved {
            slot.solved = slot.solved.saturating_add(1);
        }
        if diff.is_finite() && diff > slot.best {
            slot.best = diff;
        }
    }

    pub fn note_stale(&self, pool: usize) {
        if let Some(slot) = self.pools.lock().expect("pools").get_mut(pool) {
            slot.stale = slot.stale.saturating_add(1);
        }
    }

    pub fn set_height(&self, height: u64) {
        let active = self.active.load(Ordering::Relaxed);
        if let Some(slot) = self.pools.lock().expect("pools").get_mut(active) {
            slot.height = height;
        }
    }

    pub fn current_job_id(&self) -> String {
        self.work()
            .map(|item| item.job_id.clone())
            .unwrap_or_default()
    }

    pub fn work(&self) -> Option<Arc<WorkTemplate>> {
        self.work.lock().expect("work").clone()
    }

    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    pub fn publish(&self, mut template: WorkTemplate) {
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        template.generation = generation;
        *self.work.lock().expect("work") = Some(Arc::new(template));
        self.interrupt();
    }

    pub fn clear_work(&self) {
        self.open_wait();
        *self.work.lock().expect("work") = None;
        self.generation.fetch_add(1, Ordering::Relaxed);
        self.interrupt();
    }

    fn open_wait(&self) {
        let now = Instant::now();
        let mut pools = self.pools.lock().expect("pools");
        let active = self.active.load(Ordering::Relaxed);
        if let Some(slot) = pools.get_mut(active) {
            if slot.wait_open.is_none() {
                slot.wait_open = Some(now);
            }
        }
    }

    pub fn register_stop(&self, stop: StopFlag) {
        self.stops.lock().expect("stops").push(stop);
    }

    /// Drop a worker's stop handle. Call this before freeing its hasher.
    /// `interrupt` holds this same lock while it signals, so a removed
    /// handle is not signaled after the call returns.
    pub fn unregister_stop(&self, stop: StopFlag) {
        self.stops
            .lock()
            .expect("stops")
            .retain(|existing| !existing.same_hasher(stop));
    }

    pub fn interrupt(&self) {
        for stop in self.stops.lock().expect("stops").iter() {
            stop.set(true);
        }
    }

    /// Stop hashing and drop the pool socket. The control `quit` command uses this.
    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.disconnect.store(true, Ordering::Relaxed);
        self.interrupt();
    }

    /// The pool socket is up. Uptime still starts at the first job, not here.
    pub fn mark_connected(&self) {
        self.connecting.store(false, Ordering::Relaxed);
        self.connected.store(true, Ordering::Relaxed);
        self.connected_pool
            .store(self.active.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

impl Shared {
    /// `wall_us` is time since the worker started the round. `hash_us` is time
    /// inside the hash loop. Both are microseconds, including a round shorter
    /// than one millisecond.
    pub fn add_hashes(&self, index: usize, hashes: u64, wall_us: u64, hash_us: u64) {
        let now = Instant::now();
        let mut stats = self.stats.lock().expect("stats");
        let mut paced = false;
        if let Some(worker) = stats.workers.get_mut(index) {
            worker.hashes = worker.hashes.saturating_add(hashes);
            worker.micros = worker.micros.saturating_add(wall_us);
            if hashes > 0 {
                worker.recent.push_back(Sample { at: now, hashes });
            }
            let cutoff = now.checked_sub(RECENT_WINDOW).unwrap_or(now);
            while worker
                .recent
                .front()
                .is_some_and(|sample| sample.at < cutoff)
            {
                worker.recent.pop_front();
            }
            if hashes > 0 && hash_us > 0 {
                worker.hashing.push_back(HashSpan {
                    hashes,
                    micros: hash_us,
                });
                let mut total = worker.hashing.iter().map(|span| span.micros).sum::<u64>();
                while worker.hashing.len() > 1 {
                    let front = worker.hashing.front().map(|span| span.micros).unwrap_or(0);
                    if total.saturating_sub(front) < HASH_WINDOW_US {
                        break;
                    }
                    total = total.saturating_sub(front);
                    worker.hashing.pop_front();
                }
                let pace = hash_mhs(worker);
                if pace > worker.interval_peak {
                    worker.interval_peak = pace;
                }
                paced = true;
            }
        }
        if paced {
            let combined: f64 = stats.workers.iter().map(hash_mhs).sum();
            if combined > stats.interval_total {
                stats.interval_total = combined;
            }
        }
    }

    /// Peaks for one status line, then zero them for the next window.
    /// The control socket does not call this. A window with no new hash
    /// span stays at zero instead of repeating the last pace.
    pub fn take_status_peaks(&self) -> StatusPeaks {
        let mut stats = self.stats.lock().expect("stats");
        let workers = stats
            .workers
            .iter_mut()
            .map(|meter| {
                let peak = meter.interval_peak;
                meter.interval_peak = 0.0;
                peak
            })
            .collect();
        let total = stats.interval_total;
        stats.interval_total = 0.0;
        StatusPeaks { total, workers }
    }

    pub fn set_xnsub(&self, accepted: bool) {
        let active = self.active.load(Ordering::Relaxed);
        if let Some(slot) = self.pools.lock().expect("pools").get_mut(active) {
            slot.xnsub = accepted;
        }
    }

    /// `pool` is the pool the share was submitted to, not whichever pool is
    /// active when the answer arrives. `worker` is the meter index that found
    /// the share. Accept and reject both move the last-share clock.
    pub fn share_result(
        &self,
        pool: usize,
        worker: Option<usize>,
        accepted: bool,
        latency_ms: i64,
    ) {
        let now = Instant::now();
        let mut pools = self.pools.lock().expect("pools");
        let mut stats = self.stats.lock().expect("stats");
        if let Some(slot) = pools.get_mut(pool) {
            if accepted {
                slot.accepted = slot.accepted.saturating_add(1);
                if let Some(index) = worker {
                    if let Some(meter) = stats.workers.get_mut(index) {
                        meter.accepted = meter.accepted.saturating_add(1);
                    }
                }
            } else {
                slot.rejected = slot.rejected.saturating_add(1);
            }
            slot.last_share = Some(now);
            slot.latency_ms = latency_ms;
        }
    }

    pub fn mark_disconnected(&self) {
        let was_up = self.connected.swap(false, Ordering::Relaxed);
        self.connecting.store(false, Ordering::Relaxed);
        if !was_up {
            return;
        }
        let index = self.connected_pool.load(Ordering::Relaxed);
        if let Some(slot) = self.pools.lock().expect("pools").get_mut(index) {
            slot.disconnects = slot.disconnects.saturating_add(1);
            slot.xnsub = false;
        }
    }

    pub fn hashrate_mhs(&self) -> f64 {
        self.stats
            .lock()
            .expect("stats")
            .workers
            .iter()
            .map(worker_mhs)
            .sum()
    }

    pub fn snapshot(&self) -> Snapshot {
        let now = Instant::now();
        let pools = self.pools.lock().expect("pools");
        let stats = self.stats.lock().expect("stats");
        let work = self.work.lock().expect("work");
        let active = self.active.load(Ordering::Relaxed);
        let gpu_at = stats.workers.len().saturating_sub(self.gpu_names.len());
        let last = stats.workers.len();
        let mut solvers = Vec::with_capacity(last);
        let mut solvers_now = Vec::with_capacity(last);
        let mut solvers_accepted = Vec::with_capacity(last);
        for (index, meter) in stats.workers.iter().enumerate() {
            let name = if index >= gpu_at && index - gpu_at < self.gpu_names.len() {
                self.gpu_names[index - gpu_at].clone()
            } else {
                format!("cpu{:02}", index + 1)
            };
            solvers.push((name.clone(), round3(worker_mhs(meter))));
            solvers_now.push((name, round3(recent_mhs(meter, self.start, now))));
            solvers_accepted.push(meter.accepted);
        }
        let total_mhs = round3(solvers.iter().map(|(_, speed)| *speed).sum());
        let total_mhs_now = round3(solvers_now.iter().map(|(_, speed)| *speed).sum());
        let wall_now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let uptime = self.start.elapsed().as_secs();
        let live_job = work.as_ref().map(|item| item.job_id.clone());
        let live_extra = work.as_ref().map(|item| item.extranonce.clone());
        let mut pool_views = Vec::with_capacity(pools.len());
        for (index, slot) in pools.iter().enumerate() {
            let on = index == active;
            let uptime_secs = if on {
                slot.work_since
                    .map(|at| now.saturating_duration_since(at).as_secs())
                    .unwrap_or(0)
            } else {
                slot.uptime_held
            };
            let open_wait = if on {
                slot.wait_open
                    .map(|at| now.saturating_duration_since(at).as_secs())
                    .unwrap_or(0)
            } else {
                0
            };
            pool_views.push(PoolView {
                name: slot.name.clone(),
                url: slot.endpoint.url_base(),
                wallet: slot.endpoint.wallet.clone(),
                solved: slot.solved,
                accepted: slot.accepted,
                rejected: slot.rejected,
                stale: slot.stale,
                height: slot.height,
                job_id: if on {
                    live_job.clone().unwrap_or_default()
                } else {
                    slot.job_id.clone()
                },
                share_diff: slot.share_diff,
                net_diff: slot.net_diff,
                best: slot.best,
                extranonce: if on {
                    live_extra.clone().unwrap_or_default()
                } else {
                    slot.extranonce.clone()
                },
                latency_ms: slot.latency_ms,
                disconnects: slot.disconnects,
                wait_secs: slot.wait_secs.saturating_add(open_wait),
                uptime: uptime_secs,
                last_share_secs: match slot.last_share {
                    Some(at) => now.saturating_duration_since(at).as_secs(),
                    None => uptime,
                },
            });
        }
        let active_view = pool_views.get(active);
        let total_accepted = pool_views.iter().map(|pool| pool.accepted).sum();
        let total_rejected = pool_views.iter().map(|pool| pool.rejected).sum();
        Snapshot {
            total_accepted,
            total_mhs,
            total_mhs_now,
            uptime,
            time: wall_now,
            solvers,
            solvers_now,
            solvers_accepted,
            accepted: total_accepted,
            rejected: total_rejected,
            disconnects: active_view.map(|pool| pool.disconnects).unwrap_or(0),
            pool_uptime: active_view.map(|pool| pool.uptime).unwrap_or(0),
            last_share_secs: active_view
                .map(|pool| pool.last_share_secs)
                .unwrap_or(uptime),
            active_pool: active,
            pool_views,
            sensors: self.sensors_report(),
        }
    }
}

impl Shared {
    pub(crate) fn store_sensors(&self, report: crate::telemetry::SensorReport) {
        *self.sensors.lock().expect("sensors") = report;
    }

    pub(crate) fn sensors_report(&self) -> crate::telemetry::SensorReport {
        let mut report = self.sensors.lock().expect("sensors").clone();
        self.stamp_reasons(&mut report);
        crate::telemetry::finish_report(&mut report);
        report
    }

    pub(crate) fn uptime_secs(&self) -> u64 {
        self.start.elapsed().as_secs()
    }

    pub(crate) fn recent_mhs_list(&self) -> Vec<f64> {
        let now = Instant::now();
        let stats = self.stats.lock().expect("stats");
        stats
            .workers
            .iter()
            .map(|meter| recent_mhs(meter, self.start, now))
            .collect()
    }

    pub(crate) fn worker_held(&self, index: usize) -> bool {
        self.pause_reason(index).is_some()
    }

    pub(crate) fn all_workers_held(&self) -> bool {
        !self.holds.is_empty() && (0..self.holds.len()).all(|index| self.worker_held(index))
    }

    /// Thermal wins over an API hold. The text is stable for the control socket.
    pub(crate) fn pause_reason(&self, index: usize) -> Option<&'static str> {
        let hold = self.holds.get(index)?;
        match hold.thermal.load(Ordering::Relaxed) {
            THERMAL_CPU => Some("cpu-temp"),
            THERMAL_GPU => Some("gpu-temp"),
            _ if hold.api.load(Ordering::Relaxed) => Some("api"),
            _ => None,
        }
    }

    pub(crate) fn set_thermal(&self, index: usize, code: u8) {
        if let Some(hold) = self.holds.get(index) {
            hold.thermal.store(code, Ordering::Relaxed);
        }
    }

    /// `None` holds every worker. A worker index that does not exist fails.
    pub(crate) fn set_api_hold(&self, index: Option<usize>, held: bool) -> bool {
        match index {
            Some(index) => {
                let Some(hold) = self.holds.get(index) else {
                    return false;
                };
                hold.api.store(held, Ordering::Relaxed);
                true
            }
            None => {
                if self.holds.is_empty() {
                    return false;
                }
                for hold in &self.holds {
                    hold.api.store(held, Ordering::Relaxed);
                }
                true
            }
        }
    }

    fn stamp_reasons(&self, report: &mut crate::telemetry::SensorReport) {
        let cpu_count = self.worker_count.saturating_sub(self.gpu_names.len());
        let mut cpu_reason = None;
        for index in 0..cpu_count {
            if let Some(reason) = self.pause_reason(index) {
                cpu_reason = prefer_reason(cpu_reason, reason);
            }
        }
        report.cpu.paused_reason = cpu_reason.map(str::to_string);
        for (offset, gpu) in report.gpus.iter_mut().enumerate() {
            gpu.paused_reason = self
                .pause_reason(cpu_count.saturating_add(offset))
                .map(str::to_string);
        }
        for worker in &mut report.workers {
            let reason = self.pause_reason(worker.index).map(str::to_string);
            if reason.is_some() {
                worker.zero_hashrate = false;
            }
            worker.paused_reason = reason;
        }
    }
}

fn prefer_reason(current: Option<&'static str>, next: &'static str) -> Option<&'static str> {
    match current {
        Some("cpu-temp" | "gpu-temp") => current,
        _ if next == "cpu-temp" || next == "gpu-temp" => Some(next),
        Some(_) => current,
        None => Some(next),
    }
}

fn fresh_slot(spec: PoolSpec) -> PoolSlot {
    PoolSlot {
        endpoint: spec.endpoint,
        name: spec.name,
        disabled: spec.disabled,
        time_limit: spec
            .time_limit_secs
            .filter(|secs| *secs > 0)
            .map(Duration::from_secs),
        shares_limit: spec.shares_limit.filter(|count| *count > 0),
        selected_at: None,
        accepted: 0,
        rejected: 0,
        solved: 0,
        stale: 0,
        best: 0.0,
        disconnects: 0,
        wait_secs: 0,
        wait_open: None,
        last_share: None,
        work_since: None,
        uptime_held: 0,
        share_diff: 0.0,
        net_diff: 0.0,
        height: 0,
        job_id: String::new(),
        extranonce: String::new(),
        latency_ms: -1,
        xnsub: false,
        session_id: None,
        trust_pool: spec.trust_pool,
        proxy: spec.proxy,
    }
}

fn freeze_slot(slot: &mut PoolSlot, now: Instant) {
    if let Some(open) = slot.wait_open.take() {
        slot.wait_secs = slot
            .wait_secs
            .saturating_add(now.saturating_duration_since(open).as_secs());
    }
    if let Some(since) = slot.work_since.take() {
        slot.uptime_held = now.saturating_duration_since(since).as_secs();
    }
}

fn arrive_slot(slot: &mut PoolSlot, now: Instant) {
    slot.work_since = None;
    slot.uptime_held = 0;
    slot.wait_open = Some(now);
    slot.selected_at = Some(now);
    slot.job_id.clear();
    slot.extranonce.clear();
}

fn next_enabled(pools: &[PoolSlot], current: usize) -> Option<usize> {
    let count = pools.len();
    if count == 0 {
        return None;
    }
    for step in 1..count {
        let index = (current + step) % count;
        if !pools[index].disabled {
            return Some(index);
        }
    }
    None
}

pub fn worker_mhs(meter: &WorkerMeter) -> f64 {
    if meter.micros == 0 {
        0.0
    } else {
        (meter.hashes as f64) / (meter.micros as f64 / 1_000_000.0) / 1_000_000.0
    }
}

/// Hashes divided by time spent inside the hash loop, over about the last
/// second of that loop. Empty until the worker has hashed.
fn hash_mhs(meter: &WorkerMeter) -> f64 {
    let hashes: u64 = meter.hashing.iter().map(|span| span.hashes).sum();
    let micros: u64 = meter.hashing.iter().map(|span| span.micros).sum();
    if micros == 0 {
        0.0
    } else {
        (hashes as f64) / (micros as f64 / 1_000_000.0) / 1_000_000.0
    }
}

/// Hashes landed in the trailing window, divided by that window.
/// A run younger than the window is divided by its age instead.
fn recent_mhs(meter: &WorkerMeter, start: Instant, now: Instant) -> f64 {
    let age = now.saturating_duration_since(start);
    if age.is_zero() {
        return 0.0;
    }
    let span = age.min(RECENT_WINDOW);
    let cutoff = now.checked_sub(span).unwrap_or(start);
    let hashes: u64 = meter
        .recent
        .iter()
        .filter(|sample| sample.at >= cutoff)
        .map(|sample| sample.hashes)
        .sum();
    (hashes as f64) / span.as_secs_f64() / 1_000_000.0
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}
