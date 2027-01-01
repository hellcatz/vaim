// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Pool connection and in-process workers.
//!
//! Each worker owns a hasher on its own thread. Shares go to the pool socket
//! through a queue, with no stdin job line on this path.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::affinity::{self, LoadNote};
use crate::config::{
    background_log_path, foundation_warning, open_background_log, parse_args, prepare_child_launch,
    wants_detach, Background, Cli, Config, GpuPlan, OpenClMode, DETACHED_ENV, SECRET_ENV,
};
use crate::control;
use crate::error::Error;
use crate::hash::{self, Hasher};
use crate::job::{self, Job};
use crate::log;
#[cfg(feature = "opencl")]
use crate::probe::print_devices;
use crate::probe::{
    collect_devices, cpu_plans, gpu_meter_name, lanes_width_list, missing_gpu_detail,
    require_opencl, CpuPlan,
};
use crate::session::{
    enqueue_share, session_loop, stopping, SessionOpts, ShareMsg, ShareQueue, SHARE_QUEUE_CAP,
};
use crate::state::Shared;
use crate::stratum::AGENT;

// SAFETY: a signal handler may only store this atomic. No allocation, no lock.
extern "C" fn on_signal(_: libc::c_int) {
    crate::interrupt::note();
}

pub fn run_args(args: Vec<String>) -> Result<(), Error> {
    match parse_args(args).map_err(|err| err.or_component("config"))? {
        Cli::Help(topic) => crate::help::print(topic.as_deref()),
        Cli::Version => {
            println!("{AGENT}");
            Ok(())
        }
        Cli::Devices(platform) => {
            require_opencl()?;
            #[cfg(feature = "opencl")]
            print_devices(platform.as_deref())?;
            #[cfg(not(feature = "opencl"))]
            let _ = platform;
            Ok(())
        }
        Cli::Run(config) => run_miner(*config).map_err(|err| err.or_component("main")),
    }
}

/// Agent, pool URL, wallet, CPU worker count, and CPU model.
/// The pool password is not logged.
fn startup_lines(url: &str, wallet: &str, workers: usize) -> [String; 5] {
    [
        format!("Agent {AGENT} algo=VerusHash 2.3"),
        format!("Pool url={url}"),
        format!("Wallet {wallet}"),
        format!("CPU workers={workers}"),
        format!("CPU model={}", affinity::cpu_model()),
    ]
}

fn detach_background(background: &Background) -> Result<(), Error> {
    let log_file = match background {
        Background::Off => {
            return Err(Error::internal("main", "Background was not requested"));
        }
        Background::Discard => None,
        Background::BesideBinary | Background::Path(_) => {
            let path = background_log_path(background)?;
            Some(open_background_log(&path)?)
        }
    };
    let exe = std::env::current_exe()
        .map_err(|err| Error::io("main", format!("Cannot find this program to detach: {err}")))?;
    let mut cmd = std::process::Command::new(exe);
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let launch = prepare_child_launch(&raw)?;
    for arg in &launch.args {
        cmd.arg(arg);
    }
    cmd.env(DETACHED_ENV, "1")
        .stdin(std::process::Stdio::null());
    if let Some(path) = &launch.secret_file {
        cmd.env(SECRET_ENV, path);
    }
    match log_file {
        None => {
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        Some(file) => {
            let stderr = file.try_clone().map_err(|err| {
                if let Some(path) = &launch.secret_file {
                    let _ = std::fs::remove_file(path);
                }
                Error::io("main", format!("Cannot dup the background log: {err}"))
            })?;
            cmd.stdout(std::process::Stdio::from(file))
                .stderr(std::process::Stdio::from(stderr));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|err| {
        if let Some(path) = &launch.secret_file {
            let _ = std::fs::remove_file(path);
        }
        Error::io("main", format!("Cannot start in the background: {err}"))
    })?;
    std::process::exit(0);
}

fn run_miner(config: Config) -> Result<(), Error> {
    if config.lanes_width.is_some() && !hash::lanes_can_run() {
        return Err(Error::config("Lanes is not available on this CPU"));
    }
    if !matches!(config.gpus, GpuPlan::Off) {
        require_opencl()?;
    }
    let already = std::env::var_os(DETACHED_ENV).is_some();
    if wants_detach(&config.background, already) {
        detach_background(&config.background)?;
    }
    install_signals();
    let devices = collect_devices(
        &config.gpus,
        config.opencl_platform.as_deref(),
        config.opencl_mode.map(OpenClMode::as_str),
        config.opencl_bench,
        config.opencl_batch.unwrap_or(0),
        config.retune,
    )?;
    if !matches!(config.gpus, GpuPlan::Off) && devices.is_empty() {
        return Err(Error::gpu(missing_gpu_detail()));
    }
    let start = config
        .pools
        .iter()
        .find(|pool| !pool.disabled)
        .unwrap_or(&config.pools[0]);
    let startup = startup_lines(
        &start.endpoint.url_base(),
        &start.endpoint.wallet,
        config.threads,
    );
    log::info("main", &startup[0]);
    if config.default_wallet {
        log::warn("main", &foundation_warning(&start.endpoint.wallet));
    }
    log::info("main", &startup[1]);
    if config.pools.len() > 1 {
        log::info("main", &format!("Pools count={}", config.pools.len()));
    }
    log::info("main", &startup[2]);
    log::info("main", &startup[3]);
    log::info("main", &startup[4]);
    if let Some(proxy) = &start.proxy {
        log::info(
            "main",
            &format!("Proxy host={} port={}", proxy.host, proxy.port),
        );
    }
    let pin_order = affinity::ranked_cores();
    let core_count = if pin_order.is_empty() {
        thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    } else {
        pin_order.len()
    };
    if let Some(note) = affinity::load_note(config.threads, core_count) {
        match note {
            LoadNote::Info(text) => log::info("main", &text),
            LoadNote::Warn(text) => log::warn("main", &text),
        }
    }
    let pin_to = affinity::pin_assignment(&pin_order, config.threads);
    let portable = config.mode_set && config.mode.is_portable();
    let explicit_lanes = config.mode_set && config.mode.is_lanes();
    let lanes_widths = lanes_width_list(&config, &pin_to);
    if let Some(width) = config.lanes_width {
        log::info("hash", &format!("CPU lanes width override={width}"));
    }
    if !pin_to.is_empty() {
        log::info("hash", &affinity::format_pin(&pin_to));
    }
    if config.threads > 0 && config.cpu_priority != crate::priority::DEFAULT {
        log::info("hash", &format!("CPU priority={}", config.cpu_priority));
    }
    let show_widths = (config.lanes_width.is_some() && !lanes_widths.is_empty())
        || (explicit_lanes && !pin_to.is_empty());
    if show_widths {
        log::info("hash", &affinity::format_widths(&lanes_widths));
    }
    let plans = cpu_plans(&config, &pin_to, &lanes_widths)?;
    let any_lanes = plans.iter().any(|plan| plan.mode.is_lanes());
    if config.lanes_width.is_none() && !config.mode_set && any_lanes && !pin_to.is_empty() {
        log::info("hash", &affinity::format_widths(&lanes_widths));
    }
    let gpu_mode = if explicit_lanes {
        hash::CpuMode::lanes().unwrap_or_else(hash::CpuMode::stock)
    } else {
        hash::CpuMode::stock()
    };
    if !matches!(config.gpus, GpuPlan::Off) {
        for device in &devices {
            log::info("gpu", &format!("GPU hashing on {}", device.name));
        }
    }
    let gpu_names: Vec<String> = devices
        .iter()
        .map(|device| gpu_meter_name(device.index, devices.len()))
        .collect();
    let gpu_refs: Vec<&str> = gpu_names.iter().map(String::as_str).collect();
    let worker_total = config.threads + devices.len();
    if config.pools.iter().any(|pool| pool.endpoint.ssl) {
        log::warn("net", "TLS certificate checks are off");
    }

    let connector = crate::tls::pool_tls_config()
        .map_err(|err| Error::network("net", format!("Cannot build the TLS connector: {err}")))?;

    let trust_default = config.trust_default;
    let proxy_default = config.proxy_default.clone();
    let mut shared = Shared::with_pools(config.pools, worker_total, &gpu_refs);
    shared.set_trust_default(trust_default);
    shared.set_proxy_default(proxy_default);
    shared.tune_retry(config.timeout, config.pause, config.give_up);
    let shared = Arc::new(shared);
    let plan = shared.retry_plan();
    let give_up = match plan.give_up_after {
        Some(limit) => limit.to_string(),
        None => "forever".to_string(),
    };
    log::info(
        "main",
        &format!(
            "Retry pause_s={} timeout_s={} retries={give_up}",
            plan.pause_fail.as_secs(),
            plan.connect.as_secs()
        ),
    );
    let control_allow = config.control_allow.clone();
    let watches: Vec<crate::telemetry::GpuWatch> = devices
        .iter()
        .enumerate()
        .map(|(offset, device)| crate::telemetry::GpuWatch {
            worker: config.threads + offset,
            index: device.index,
            pci: device.pci.clone(),
            name: gpu_names[offset].clone(),
        })
        .collect();
    if config.max_cpu_temp.is_some() || config.max_gpu_temp.is_some() {
        log::info(
            "temp",
            &format!(
                "Thermal limits cpu={} gpu={} resume_margin={}C",
                temp_limit_text(config.max_cpu_temp),
                temp_limit_text(config.max_gpu_temp),
                config.temp_margin.round() as i32
            ),
        );
        #[cfg(not(target_os = "linux"))]
        log::info(
            "temp",
            "Temperature sensors are not available on this platform",
        );
    }
    let sensor_thread = crate::telemetry::spawn(
        Arc::clone(&shared),
        crate::telemetry::Policy {
            max_cpu_c: config.max_cpu_temp,
            max_gpu_c: config.max_gpu_temp,
            margin_c: config.temp_margin,
        },
        config.threads,
        watches,
    );
    let control_handle = if let Some(bind) = config.control {
        let control_shared = Arc::clone(&shared);
        match thread::Builder::new()
            .name("control".to_string())
            .spawn(move || control::serve(control_shared, bind.addr, bind.port, control_allow))
        {
            Ok(handle) => Some(handle),
            Err(err) => {
                let message =
                    Error::internal("control", format!("Cannot start the control thread: {err}"));
                join_started(&shared, Vec::new(), sensor_thread, None);
                return Err(message);
            }
        }
    } else {
        None
    };

    let (tx, rx) = mpsc::sync_channel::<ShareMsg>(SHARE_QUEUE_CAP);
    let share_queue = Arc::new(ShareQueue::new());
    let mut workers = Vec::new();
    let worker_count = worker_total as u32;
    let gpu_count = devices.len() as u32;
    if config.threads > 0 && gpu_count > 0 {
        log::info(
            "hash",
            &format!(
                "Nonce split cpu_span={} gpu_span={}",
                job::counter_span(0, worker_count, gpu_count),
                job::counter_span(config.threads as u32, worker_count, gpu_count),
            ),
        );
    }
    let keep_lanes_width = config.lanes_width.is_some();
    let cpu_priority = config.cpu_priority;
    for index in 0..config.threads {
        let worker_shared = Arc::clone(&shared);
        let tx = tx.clone();
        let share_queue = Arc::clone(&share_queue);
        let pinned = pin_to.get(index).copied();
        let plan = plans.get(index).copied().unwrap_or_else(CpuPlan::stock);
        let mode = plan.mode;
        let mut lanes_width = plan.lanes_width;
        match thread::Builder::new()
            .name(format!("cpu{index}"))
            .spawn(move || {
                if let Some(core) = pinned {
                    if let Err(err) = affinity::pin_current(core) {
                        log::warn(
                            "hash",
                            &format!(
                                "CPU pin failed worker=cpu{:02} cpu={}: {err}",
                                index + 1,
                                core.id
                            ),
                        );
                        if !keep_lanes_width {
                            lanes_width = 0;
                        }
                    }
                }
                crate::priority::apply(cpu_priority);
                worker(
                    index,
                    worker_count,
                    gpu_count,
                    None,
                    true,
                    mode,
                    portable,
                    lanes_width,
                    worker_shared,
                    tx,
                    share_queue,
                )
            }) {
            Ok(handle) => workers.push(handle),
            Err(err) => {
                let message =
                    Error::internal("worker", format!("Cannot start a worker thread: {err}"));
                join_started(&shared, workers, sensor_thread, control_handle);
                return Err(message);
            }
        }
    }
    for (offset, device) in devices.iter().enumerate() {
        let worker_shared = Arc::clone(&shared);
        let tx = tx.clone();
        let share_queue = Arc::clone(&share_queue);
        let seat = GpuSeat {
            slot: device.slot,
            name: gpu_names[offset].clone(),
        };
        let index = config.threads + offset;
        let thread_name = seat.name.clone();
        let allow_cpu = config.threads > 0;
        match thread::Builder::new().name(thread_name).spawn(move || {
            worker(
                index,
                worker_count,
                gpu_count,
                Some(seat),
                allow_cpu,
                gpu_mode,
                portable,
                0,
                worker_shared,
                tx,
                share_queue,
            )
        }) {
            Ok(handle) => workers.push(handle),
            Err(err) => {
                let message =
                    Error::internal("worker", format!("Cannot start a GPU worker: {err}"));
                join_started(&shared, workers, sensor_thread, control_handle);
                return Err(message);
            }
        }
    }
    drop(tx);

    let quiet = config.quiet;
    let status = {
        let status_shared = Arc::clone(&shared);
        match thread::Builder::new()
            .name("status".to_string())
            .spawn(move || status_loop(status_shared, quiet))
        {
            Ok(handle) => handle,
            Err(err) => {
                let message =
                    Error::internal("status", format!("Cannot start the status thread: {err}"));
                join_started(&shared, workers, sensor_thread, control_handle);
                return Err(message);
            }
        }
    };
    let opts = SessionOpts {
        verbose: config.verbose,
        ping: config.ping,
        clean_on_prevhash: config.clean_on_prevhash,
        submit_stale: config.submit_stale,
        subscribe_extranonce: config.subscribe_extranonce,
        time_limit: config.time_limit,
        shares_limit: config.shares_limit,
        started: Instant::now(),
    };

    let session_err = session_loop(shared.clone(), rx, connector, &opts, share_queue);
    shared.shutdown.store(true, Ordering::Relaxed);
    shared.interrupt();
    wait_for_workers(workers);
    let _ = status.join();
    if let Some(handle) = sensor_thread {
        let _ = handle.join();
    }
    if let Some(handle) = control_handle {
        let _ = handle.join();
    }
    log::info("main", "Shutting down");
    session_err
}

fn wait_for_workers(handles: Vec<JoinHandle<()>>) {
    for handle in handles {
        let _ = handle.join();
    }
}

/// A worker thread failed to start. Stop the threads that already started
/// and join them before the error returns. The session has not started, so
/// this does not log the normal shutdown line.
fn join_started(
    shared: &Shared,
    workers: Vec<JoinHandle<()>>,
    sensor: Option<JoinHandle<()>>,
    control: Option<JoinHandle<()>>,
) {
    shared.shutdown.store(true, Ordering::Relaxed);
    shared.interrupt();
    wait_for_workers(workers);
    if let Some(handle) = sensor {
        let _ = handle.join();
    }
    if let Some(handle) = control {
        let _ = handle.join();
    }
}

fn install_signals() {
    // SAFETY: on_signal only stores a relaxed atomic, so it is signal-safe.
    // SA_RESTART keeps the glibc signal() behavior of restarting a blocking
    // call. SIGHUP is ignored on unix. Windows has no SIGHUP. Ctrl+C arrives
    // as SIGINT, and SIGTERM covers a console close from another process.
    unsafe {
        #[cfg(unix)]
        {
            let mut ignore: libc::sigaction = std::mem::zeroed();
            libc::sigemptyset(&mut ignore.sa_mask);
            ignore.sa_sigaction = libc::SIG_IGN;
            ignore.sa_flags = libc::SA_RESTART;
            libc::sigaction(libc::SIGHUP, &ignore, std::ptr::null_mut());

            let mut stop: libc::sigaction = std::mem::zeroed();
            libc::sigemptyset(&mut stop.sa_mask);
            stop.sa_sigaction = on_signal as *const () as libc::sighandler_t;
            stop.sa_flags = libc::SA_RESTART;
            libc::sigaction(libc::SIGINT, &stop, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &stop, std::ptr::null_mut());
        }
        #[cfg(not(unix))]
        {
            libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
            libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        }
    }
}

struct GpuSeat {
    slot: i32,
    name: String,
}

/// Log the first GPU failure. Returns true when the worker should sleep
/// instead of hashing on the CPU.
#[cfg(feature = "opencl")]
fn leave_gpu(worker_name: &str, detail: &str, allow_cpu: bool, told: &mut bool) -> bool {
    if !*told {
        *told = true;
        if allow_cpu {
            log::error(
                "gpu",
                &format!(
                    "GPU hash failed worker={worker_name}: {detail}; this worker is hashing on the CPU"
                ),
            );
        } else {
            log::error(
                "gpu",
                &format!("GPU hash failed worker={worker_name}: {detail}; CPU mining is off"),
            );
        }
    }
    !allow_cpu
}

type ShareSubmit<'a> = dyn FnMut(&Job, u32, Option<&[u8; 32]>) + 'a;

#[expect(
    clippy::too_many_arguments,
    reason = "one worker loop is a single call, not a stored context"
)]
fn worker(
    index: usize,
    workers: u32,
    gpus: u32,
    gpu: Option<GpuSeat>,
    allow_cpu: bool,
    mode: hash::CpuMode,
    portable: bool,
    lanes_width: u32,
    shared: Arc<Shared>,
    submits: SyncSender<ShareMsg>,
    share_queue: Arc<ShareQueue>,
) {
    let worker_name = match &gpu {
        Some(seat) => seat.name.clone(),
        None => format!("cpu{index}"),
    };
    #[cfg(feature = "opencl")]
    let mut cpu_only = gpu.is_none();
    #[cfg(not(feature = "opencl"))]
    let cpu_only = gpu.is_none();
    #[cfg(feature = "opencl")]
    let mut gpu_told = false;
    if portable {
        // The clhash pointer is chosen in the constructor. Set this first.
        hash::set_portable(true);
    }
    let mut hasher = match Hasher::new() {
        Ok(hasher) => hasher,
        Err(err) => {
            if portable {
                hash::set_portable(false);
            }
            log::error(
                "worker",
                &format!("Cannot start worker={worker_name}: {err}"),
            );
            return;
        }
    };
    if portable {
        hash::set_portable(false);
    }
    if mode.is_lanes() && lanes_width > 0 {
        hasher.set_lanes_width(lanes_width);
    }
    if portable {
        hasher.use_mode(hash::CpuMode::stock());
    } else {
        hasher.use_mode(mode);
    }
    let stop = hash::StopGuard::register(Arc::clone(&shared), &hasher);
    let mut jobs = [Job::default(), Job::default(), Job::default()];
    let mut seen = 0u64;
    let cpu = index as u32;
    let mut cursor = hash::LockCursor::new();
    let mut cpu_step = if portable {
        hash::portable_batch()
    } else {
        hash::work_size()
    };
    while !stopping(&shared) {
        if shared.paused.load(Ordering::Relaxed) || shared.worker_held(index) {
            thread::sleep(Duration::from_millis(200));
            continue;
        }
        let Some(template) = shared.work() else {
            thread::sleep(Duration::from_millis(100));
            continue;
        };
        // Each publish stores a new Arc and a new generation. The same
        // generation is the same job, so the id is not copied again.
        if template.generation != seen {
            seen = template.generation;
            if let Err(err) = job::parse_job_line(&template.line, &mut jobs) {
                // The pool session disables this pool or stops the process.
                // A worker only skips the job, so a second pool can still be mined.
                log::warn("job", &format!("Rejected job: {}", err.message()));
                thread::sleep(Duration::from_millis(200));
                continue;
            }
        }
        if !jobs[1].active {
            thread::sleep(Duration::from_millis(100));
            continue;
        }
        let target = jobs[1].target;
        let generation = template.generation;
        let pool_solution = template.pool_solution_hex.clone();
        stop.set(false);
        if shared.generation() != generation {
            stop.set(true);
        }
        let started = Instant::now();
        let pool_index = shared.active_index();
        // GPU hits carry only a nonce. Their digest is read after the round
        // so the device callback does not reenter the hasher. A CPU hit
        // already has the digest, and the share leaves during the round.
        let mut deferred: Vec<(u32, String, String, String, String)> = Vec::new();
        let batch = {
            let job = &mut jobs[1];
            let mut submit = |job: &Job, nonce: u32, hash: Option<&[u8; 32]>| {
                let admit = share_queue.admit();
                if !admit.format {
                    stop.set(true);
                    if share_queue.log_drop_once() {
                        let count = shared.note_dropped_share();
                        log::warn(
                            "pool",
                            &format!("Dropped share reason=queue full count={count}"),
                        );
                    }
                    return;
                }
                let fields = job::share_fields(job, nonce, &pool_solution);
                if let Some(hash) = hash {
                    // Blocking here would ignore pause and stall the hash round.
                    if enqueue_share(
                        &submits,
                        &shared,
                        &share_queue,
                        ShareMsg {
                            generation,
                            job_id: fields.job_id,
                            ntime_hex: fields.ntime_hex,
                            extra_hex: fields.extra_hex,
                            solution_hex: fields.solution_hex,
                            worker: index,
                            pool: pool_index,
                            hash: *hash,
                            nbits: template.nbits,
                        },
                    ) {
                        stop.set(true);
                    }
                } else {
                    deferred.push((
                        nonce,
                        fields.job_id,
                        fields.ntime_hex,
                        fields.extra_hex,
                        fields.solution_hex,
                    ));
                }
            };
            let hash_cpu = |hasher: &mut Hasher,
                            job: &mut Job,
                            cursor: &mut hash::LockCursor,
                            submit: &mut ShareSubmit| {
                hash::mine_round(
                    hasher, job, cpu, workers, gpus, cursor, cpu_step, &target, submit,
                )
            };
            let outcome = if cpu_only {
                hash_cpu(&mut hasher, job, &mut cursor, &mut submit)
            } else if let Some(seat) = &gpu {
                #[cfg(feature = "opencl")]
                {
                    let slot = seat.slot;
                    let step = hash::gpu_step(slot);
                    if step == 0 {
                        if leave_gpu(
                            &worker_name,
                            &hash::gpu_check_message(),
                            allow_cpu,
                            &mut gpu_told,
                        ) {
                            thread::sleep(Duration::from_millis(200));
                            continue;
                        }
                        cpu_only = true;
                        hash_cpu(&mut hasher, job, &mut cursor, &mut submit)
                    } else {
                        match hash::mine_round_gpu(hash::GpuRoundArgs {
                            slot,
                            cpu,
                            workers,
                            gpus,
                            work_size: step,
                            generation,
                            live: &|| shared.generation(),
                            target: &target,
                            hasher: &mut hasher,
                            job,
                            cursor: &mut cursor,
                            on_share: &mut submit,
                        }) {
                            Ok(batch) => Ok(batch),
                            Err(err) => {
                                if leave_gpu(&worker_name, err.message(), allow_cpu, &mut gpu_told)
                                {
                                    thread::sleep(Duration::from_millis(200));
                                    continue;
                                }
                                cpu_only = true;
                                hash_cpu(&mut hasher, job, &mut cursor, &mut submit)
                            }
                        }
                    }
                }
                #[cfg(not(feature = "opencl"))]
                {
                    let _ = (seat.slot, allow_cpu);
                    hash_cpu(&mut hasher, job, &mut cursor, &mut submit)
                }
            } else {
                hash_cpu(&mut hasher, job, &mut cursor, &mut submit)
            };
            match outcome {
                Ok(batch) => batch,
                Err(err) => {
                    log::error(
                        "worker",
                        &format!("Hash failed worker={worker_name}: {err}"),
                    );
                    thread::sleep(Duration::from_millis(200));
                    continue;
                }
            }
        };
        for (nonce, job_id, ntime_hex, extra_hex, solution_hex) in deferred {
            let hash = hasher.hash_one(nonce);
            if enqueue_share(
                &submits,
                &shared,
                &share_queue,
                ShareMsg {
                    generation,
                    job_id,
                    ntime_hex,
                    extra_hex,
                    solution_hex,
                    worker: index,
                    pool: pool_index,
                    hash,
                    nbits: template.nbits,
                },
            ) {
                stop.set(true);
            }
        }
        let wall_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        shared.add_hashes(index, u64::from(batch.hashes), wall_us, batch.micros);
        if cpu_only {
            cpu_step = hash::scale_cpu_step(cpu_step, batch.hashes, batch.micros);
        }
    }
    // `stop` was declared after `hasher`, so it unregisters first.
    drop(stop);
}

fn format_device(name: &str, avg: f64, peak: f64, accepted: u64) -> String {
    format!("{name} {avg} MH/s avg ({peak} peak) accepted={accepted}")
}

fn with_suffix(line: String, suffix: &str) -> String {
    if suffix.is_empty() {
        line
    } else {
        format!("{line} | {suffix}")
    }
}

fn temp_limit_text(limit: Option<f32>) -> String {
    match limit {
        Some(temp) => format!("{}C", temp.round() as i32),
        None => "off".to_string(),
    }
}

fn status_loop(shared: Arc<Shared>, quiet: bool) {
    // A slow core can still be inside the first batch at 5s, which prints 0.
    let mut next = Instant::now() + Duration::from_secs(15);
    while !stopping(&shared) {
        thread::sleep(Duration::from_millis(200));
        if Instant::now() < next {
            continue;
        }
        let snap = shared.snapshot();
        let peaks = shared.take_status_peaks();
        let peak = log::round3(peaks.total);
        log::info(
            "hash",
            &with_suffix(
                format_device("total", snap.total_mhs, peak, snap.total_accepted),
                &snap.sensors.suffix,
            ),
        );
        if !quiet {
            for (index, (name, avg)) in snap.solvers.iter().enumerate() {
                let device_peak = log::round3(peaks.workers.get(index).copied().unwrap_or(0.0));
                let accepted = snap.solvers_accepted.get(index).copied().unwrap_or(0);
                log::info("hash", &format_device(name, *avg, device_peak, accepted));
            }
        }
        let pause = shared.paused.load(Ordering::Relaxed) || shared.all_workers_held();
        next = Instant::now() + Duration::from_secs(if pause { 5 } else { 30 });
    }
}
