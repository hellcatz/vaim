// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Pool connection and in-process workers.
//!
//! Each worker owns a hasher on its own thread. Shares go to the pool socket
//! through a queue, with no stdin job line on this path.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Barrier};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{self, CryptoProvider};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, RootCertStore, SignatureScheme,
    StreamOwned,
};

use crate::affinity::{self, LoadNote};
use crate::control;
use crate::hash::{self, Hasher, StopFlag};
use crate::job::{self, Job};
use crate::log;
use crate::state::{GiveUp, LimitStatus, PoolSpec, Shared};
use crate::stratum::{
    Assembler, Effect, PoolEndpoint, Reconnect, Session, SubmitOut, WorkTemplate, AGENT,
};
use crate::tune;
use serde_json::{Map, Value};

// SAFETY: a signal handler may only store this atomic. No allocation, no lock.
extern "C" fn on_signal(_: libc::c_int) {
    crate::interrupt::note();
}

struct ShareMsg {
    generation: u64,
    job_id: String,
    ntime_hex: String,
    extra_hex: String,
    solution_hex: String,
    /// Meter index of the worker that found this share.
    worker: usize,
    /// Pool the share was hashed for.
    pool: usize,
    /// Digest in hasher order, least significant byte first.
    hash: [u8; 32],
    /// Network target of the job this share was hashed for.
    nbits: u32,
}

struct Config {
    pools: Vec<PoolSpec>,
    /// CPU workers. Every allowed core when no device is selected and no CPU
    /// count is set. Zero when devices are selected and no CPU count is set.
    /// `--cpu` and `-t` set this. Neither flag selects a device.
    threads: usize,
    /// OpenCL devices to open. Off when no device is selected.
    gpus: GpuPlan,
    /// Command socket. None leaves it off. Off unless `-b` or the config sets it.
    control: Option<control::Bind>,
    control_allow: Vec<control::WriteAllow>,
    verbose: bool,
    quiet: bool,
    ping: Option<bool>,
    /// A notify is clean only when the previous block hash changes.
    /// A job that is not clean leaves the current work alone.
    clean_on_prevhash: bool,
    submit_stale: bool,
    subscribe_extranonce: bool,
    give_up: GiveUp,
    /// Set by `-T` or the file. Absent uses 300s, or 60s with several pools.
    timeout: Option<Duration>,
    /// Set by `-R` or the file. Absent uses 30s, or 5s with several pools.
    pause: Option<Duration>,
    /// CPU hasher. Lanes and stock both run several nonces at once on the AES path.
    mode: HashMode,
    /// False when neither the command line nor the config file set `--mode`.
    mode_set: bool,
    /// `--retune`. Measure again. A set mode is not written back.
    retune: bool,
    /// `--lanes-width`. `Some` replaces the L2 width for every CPU worker.
    /// A measurement made with this set is not written to `vaim-tune.txt`.
    lanes_width: Option<u32>,
    /// Seconds from startup before the process exits.
    time_limit: Option<u64>,
    /// Accepted plus rejected shares before the process exits.
    shares_limit: Option<u64>,
    background: Background,
    /// No `-u`, URL wallet, or config user. The pools use the foundation address.
    default_wallet: bool,
    /// `--opencl-platform`. None keeps the automatic vendor-over-rusticl choice.
    opencl_platform: Option<String>,
    /// `--opencl-mode`. None keeps `VAIM_OPENCL_MODE`. Both unset tunes each GPU.
    opencl_mode: Option<OpenClMode>,
    /// `--opencl-bench`. With an explicit mode, time each kernel that matched, then mine.
    opencl_bench: bool,
    /// `--opencl-batch`. None keeps `VAIM_OPENCL_BATCH`, which defaults to 131072.
    opencl_batch: Option<u32>,
    /// CPU hashing thread priority, 0 (idle) through 5 (highest). 2 is the OS default.
    cpu_priority: u8,
    /// `--max-cpu-temp`. None leaves the CPU limit off.
    max_cpu_temp: Option<f32>,
    /// `--max-gpu-temp`. None leaves the GPU limit off.
    max_gpu_temp: Option<f32>,
    /// Degrees below the limit before a paused worker resumes.
    temp_margin: f32,
    /// Global `trust-pool`. seturl uses this. `--trust-pool` forces every pool on.
    trust_default: bool,
    /// Global proxy. seturl uses this. `--proxy` replaces every pool's proxy.
    proxy_default: Option<crate::socks::Proxy>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GpuPlan {
    Off,
    /// `--gpu` with no list. Every device, up to the open limit.
    All,
    /// Explicit 0-based indexes from `--gpu` or `-d`.
    Indexes(Vec<u32>),
}

enum DevicePick {
    None,
    Bare,
    List(Vec<u32>),
}

#[derive(Debug, PartialEq, Eq)]
enum Background {
    Off,
    Discard,
    BesideBinary,
    Path(PathBuf),
}

/// Set on the detached child. A config `background` flag must not detach again,
/// or the child would leave the log and start another process.
const DETACHED_ENV: &str = "VAIM_DETACHED";

fn wants_detach(background: &Background, already: bool) -> bool {
    !already && !matches!(background, Background::Off)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HashMode {
    Portable,
    Cpu(hash::CpuMode),
    /// `--mode single` on a build without the AES walk. It logs single and runs stock.
    SingleFallback,
}

impl HashMode {
    fn stock() -> Self {
        Self::Cpu(hash::CpuMode::stock())
    }

    fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::SingleFallback => "single",
            Self::Cpu(mode) => mode.name(),
        }
    }

    fn is_portable(self) -> bool {
        matches!(self, Self::Portable)
    }

    fn is_lanes(self) -> bool {
        matches!(self, Self::Cpu(mode) if mode.is_lanes())
    }

    fn ignores_lanes_width(self) -> bool {
        match self {
            Self::SingleFallback => true,
            Self::Cpu(mode) => mode.is_single(),
            Self::Portable => false,
        }
    }
}

/// The command line value wins when its flag was present.
fn pick<T>(set: bool, cli: T, file: T) -> T {
    if set {
        cli
    } else {
        file
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenClMode {
    Single,
    Lanes,
    Sparse,
}

impl OpenClMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Lanes => "lanes",
            Self::Sparse => "sparse",
        }
    }
}

const OPENCL_MODE_VALUES: &str = "single, lanes, or sparse";

pub fn run_args(args: Vec<String>) -> Result<(), String> {
    match parse_args(args).map_err(|err| log::tag("config", err))? {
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
        Cli::Run(config) => run_miner(*config).map_err(|err| log::tag("main", err)),
    }
}

enum Cli {
    /// `None` is the full help. `Some` is `vaim --help OPTION`.
    Help(Option<String>),
    Version,
    /// `--opencl-platform`, when the user named one.
    Devices(Option<String>),
    /// Boxed so `Cli` stays under clippy's enum size limit once `Config` holds a log path.
    Run(Box<Config>),
}

struct FileDefaults {
    pools: Vec<PoolSpec>,
    devices: Option<Vec<u32>>,
    cpu: Option<usize>,
    api_bind: Option<Option<control::Bind>>,
    api_allow: Vec<control::WriteAllow>,
    /// A config user, userpass, or wallet inside a pool URL.
    wallet_specified: bool,
    debug: bool,
    quiet: bool,
    retries: Option<GiveUp>,
    retry_pause: Option<u64>,
    timeout: Option<u64>,
    time_limit: Option<u64>,
    shares_limit: Option<u64>,
    mode: HashMode,
    mode_set: bool,
    submit_stale: bool,
    no_extranonce: bool,
    no_stratum: bool,
    clean_on_prevhash: bool,
    ping: bool,
    keepalive: bool,
    background: bool,
    opencl_platform: Option<String>,
    opencl_mode: Option<OpenClMode>,
    opencl_bench: bool,
    opencl_batch: Option<u32>,
    cpu_priority: Option<u8>,
    trust_pool: bool,
    proxy: Option<crate::socks::Proxy>,
    max_cpu_temp: Option<f32>,
    max_gpu_temp: Option<f32>,
    /// None keeps the 10 degree default.
    temp_margin: Option<f32>,
}

impl FileDefaults {
    fn empty() -> Self {
        Self {
            pools: Vec::new(),
            devices: None,
            cpu: None,
            api_bind: None,
            api_allow: Vec::new(),
            wallet_specified: false,
            debug: false,
            quiet: false,
            retries: None,
            retry_pause: None,
            timeout: None,
            time_limit: None,
            shares_limit: None,
            mode: HashMode::stock(),
            mode_set: false,
            submit_stale: false,
            no_extranonce: false,
            no_stratum: false,
            clean_on_prevhash: false,
            ping: false,
            keepalive: false,
            background: false,
            opencl_platform: None,
            opencl_mode: None,
            opencl_bench: false,
            opencl_batch: None,
            cpu_priority: None,
            trust_pool: false,
            proxy: None,
            max_cpu_temp: None,
            max_gpu_temp: None,
            temp_margin: None,
        }
    }
}

fn parse_args(args: Vec<String>) -> Result<Cli, String> {
    let mut urls = Vec::new();
    let mut wallet = String::new();
    let mut wallet_set = false;
    let mut password = "x".to_string();
    let mut password_set = false;
    let mut cpu_threads = 1usize;
    let mut cpu_set = false;
    let mut picked = DevicePick::None;
    let mut config_path = None;
    let mut bind = None;
    let mut bind_set = false;
    let mut allow = Vec::new();
    let mut allow_set = false;
    let mut force_ssl = false;
    let mut debug = false;
    let mut quiet = false;
    let mut ping = false;
    let mut keepalive = false;
    let mut clean_on_prevhash = false;
    let mut submit_stale = false;
    let mut no_extranonce = false;
    let mut retries = GiveUp::Default;
    let mut retries_set = false;
    let mut retry_pause = 0u64;
    let mut retry_pause_set = false;
    let mut timeout_secs = 0u64;
    let mut timeout_set = false;
    let mut time_limit = None;
    let mut time_limit_set = false;
    let mut shares_limit = None;
    let mut shares_limit_set = false;
    let mut mode = HashMode::stock();
    let mut mode_set = false;
    let mut retune = false;
    let mut lanes_width = None;
    let mut background = Background::Off;
    let mut list_devices = false;
    let mut opencl_platform = None;
    let mut opencl_platform_set = false;
    let mut opencl_mode = None;
    let mut opencl_mode_set = false;
    let mut opencl_bench = false;
    let mut opencl_batch = None;
    let mut opencl_batch_set = false;
    let mut cpu_priority = crate::priority::DEFAULT;
    let mut cpu_priority_set = false;
    let mut trust_pool_set = false;
    let mut proxy_text = String::new();
    let mut proxy_set = false;
    let mut max_cpu_temp = 0u64;
    let mut max_cpu_set = false;
    let mut max_gpu_temp = 0u64;
    let mut max_gpu_set = false;
    let mut temp_margin = 0u64;
    let mut temp_margin_set = false;
    let mut index = 0;
    while index < args.len() {
        let (name, inline) = split_opt(&args[index]);
        if name == "-h" || name == "--help" {
            let topic = inline.or_else(|| args.get(index + 1).cloned());
            return Ok(Cli::Help(topic.filter(|value| !value.is_empty())));
        }
        if name == "-V" || name == "--version" {
            reject_value(&name, &inline)?;
            return Ok(Cli::Version);
        }
        if name == "-n" || name == "--ndevs" {
            reject_value(&name, &inline)?;
            list_devices = true;
            index += 1;
            continue;
        }
        if name == "--no-stratum" {
            return Err(stratum_required());
        }
        if name == "--ssl" || name == "--tls" {
            reject_value(&name, &inline)?;
            force_ssl = true;
            index += 1;
            continue;
        }
        if name == "--trust-pool" {
            reject_value(&name, &inline)?;
            trust_pool_set = true;
            index += 1;
            continue;
        }
        if name == "-x" || name == "--proxy" {
            proxy_set = true;
            proxy_text = flag_value(&args, &mut index, &name, inline)?;
            continue;
        }
        if name == "--ping" {
            reject_value(&name, &inline)?;
            ping = true;
            index += 1;
            continue;
        }
        if name == "--retune" {
            reject_value(&name, &inline)?;
            retune = true;
            index += 1;
            continue;
        }
        if name == "--opencl-bench" {
            reject_value(&name, &inline)?;
            opencl_bench = true;
            index += 1;
            continue;
        }
        if name == "--keep-alive" {
            reject_value(&name, &inline)?;
            keepalive = true;
            index += 1;
            continue;
        }
        if name == "--clean-on-prevhash" {
            reject_value(&name, &inline)?;
            clean_on_prevhash = true;
            index += 1;
            continue;
        }
        if name == "-q" || name == "--quiet" {
            reject_value(&name, &inline)?;
            quiet = true;
            index += 1;
            continue;
        }
        if name == "-D" || name == "--debug" || name == "-P" || name == "--protocol-dump" {
            reject_value(&name, &inline)?;
            debug = true;
            index += 1;
            continue;
        }
        if name == "-B" || name == "--background" {
            background = take_background(&args, &mut index, &name, inline)?;
            continue;
        }
        if name == "--submit-stale" {
            reject_value(&name, &inline)?;
            submit_stale = true;
            index += 1;
            continue;
        }
        if name == "--no-extranonce" {
            reject_value(&name, &inline)?;
            no_extranonce = true;
            index += 1;
            continue;
        }
        if name == "--no-color" || is_ignored_switch(&name) {
            reject_value(&name, &inline)?;
            index += 1;
            continue;
        }
        if name == "--cpu" {
            cpu_set = true;
            cpu_threads = match take_cpu(&args, &mut index, inline)? {
                Some(count) => count,
                None => default_cpu_count(),
            };
            continue;
        }
        if name == "--gpu" {
            picked = take_gpu(&args, &mut index, inline)?;
            continue;
        }
        if name == "--lanes-width" {
            lanes_width = Some(take_lanes_width(&args, &mut index, inline)?);
            continue;
        }
        if name == "--cpu-priority" {
            cpu_priority_set = true;
            cpu_priority = parse_cpu_priority(&flag_value(&args, &mut index, &name, inline)?)?;
            continue;
        }
        if is_ignored_value(&name) {
            let _ = flag_value(&args, &mut index, &name, inline)?;
            continue;
        }
        if !takes_value(&name) {
            return Err(log::fail(
                "config",
                format!("Unknown argument arg={name}; run vaim --help"),
            ));
        }
        let value = flag_value(&args, &mut index, &name, inline)?;
        match name.as_str() {
            "-c" | "--config" => config_path = Some(value),
            "-o" | "--url" | "--pool" => urls.push(value),
            "-u" | "--user" | "--wallet" => {
                wallet_set = true;
                wallet = value;
            }
            "-p" | "--pwd" | "--pass" | "--password" => {
                password_set = true;
                password = value;
            }
            "-O" | "--userpass" => {
                let (user, pass) = split_userpass(&value, "userpass")?;
                wallet_set = true;
                password_set = true;
                wallet = user;
                password = pass;
            }
            "-a" | "--algo" => ensure_verus(&value, "Argument")?,
            "-t" | "--threads" => {
                cpu_set = true;
                cpu_threads = check_threads(parse_threads(&value)?)?;
            }
            "-d" | "--devices" => picked = DevicePick::List(parse_gpu_list(&value)?),
            "-b" | "--api-bind" => {
                bind_set = true;
                bind = control::parse_bind(&value)?;
            }
            "--api-allow" => {
                allow_set = true;
                allow = control::parse_allow(&value)?;
            }
            "-r" | "--retries" => {
                retries_set = true;
                retries = parse_retries(&value)?;
            }
            "-R" | "--retry-pause" => {
                retry_pause_set = true;
                retry_pause = parse_seconds(&value, "retry-pause")?;
            }
            "-T" | "--timeout" => {
                timeout_set = true;
                timeout_secs = parse_seconds(&value, "timeout")?;
                if timeout_secs == 0 {
                    return Err(log::fail("config", "Timeout must be at least 1 second"));
                }
            }
            "--time-limit" => {
                time_limit_set = true;
                let secs = parse_seconds(&value, "time-limit")?;
                time_limit = (secs > 0).then_some(secs);
            }
            "--shares-limit" => {
                shares_limit_set = true;
                let count = parse_seconds(&value, "shares-limit")?;
                shares_limit = (count > 0).then_some(count);
            }
            "--mode" => {
                mode_set = true;
                mode = parse_mode(&value)?;
            }
            "--opencl-platform" => {
                opencl_platform_set = true;
                opencl_platform = Some(value);
            }
            "--opencl-mode" => {
                opencl_mode_set = true;
                opencl_mode = Some(parse_opencl_mode(&value)?);
            }
            "--opencl-batch" => {
                opencl_batch_set = true;
                opencl_batch = Some(parse_opencl_batch(&value)?);
            }
            "--max-cpu-temp" => {
                max_cpu_set = true;
                max_cpu_temp = parse_temp_c(&value, "max-cpu-temp")?;
            }
            "--max-gpu-temp" => {
                max_gpu_set = true;
                max_gpu_temp = parse_temp_c(&value, "max-gpu-temp")?;
            }
            "--temp-resume-margin" => {
                temp_margin_set = true;
                temp_margin = parse_temp_c(&value, "temp-resume-margin")?;
            }
            _ => {
                return Err(log::fail(
                    "config",
                    format!("Unknown argument arg={name}; run vaim --help"),
                ))
            }
        }
    }

    let file = load_file(config_path.as_deref(), urls.is_empty())?;
    if file.no_stratum {
        return Err(stratum_required());
    }
    let opencl_platform = pick(
        opencl_platform_set,
        opencl_platform,
        file.opencl_platform.clone(),
    );
    let opencl_mode = pick(opencl_mode_set, opencl_mode, file.opencl_mode);
    let opencl_bench = opencl_bench || file.opencl_bench;
    let opencl_batch = pick(opencl_batch_set, opencl_batch, file.opencl_batch);
    if list_devices {
        return Ok(Cli::Devices(opencl_platform));
    }
    let gpu_requested = !matches!(picked, DevicePick::None) || file.devices.is_some();
    let threads = if cpu_set {
        cpu_threads
    } else if let Some(count) = file.cpu {
        check_threads(count)?
    } else if gpu_requested {
        0
    } else {
        default_cpu_count()
    };
    let gpus = match picked {
        DevicePick::List(list) => GpuPlan::Indexes(list),
        DevicePick::Bare => GpuPlan::All,
        DevicePick::None => {
            if let Some(list) = file.devices {
                GpuPlan::Indexes(list)
            } else {
                GpuPlan::Off
            }
        }
    };
    let control = pick(bind_set, bind, file.api_bind.unwrap_or_default());
    let control_allow = pick(allow_set, allow, file.api_allow);
    if let Some(bind) = control {
        if !bind.addr.is_loopback() && control_allow.is_empty() {
            return Err(log::fail(
                "config",
                format!(
                    "Control socket {}:{} is not loopback and api-allow is empty",
                    bind.addr, bind.port
                ),
            ));
        }
    }

    let wallet_in_urls = urls.iter().any(|url| url_has_wallet(url));
    let default_wallet = !wallet_set && !wallet_in_urls && !file.wallet_specified;
    let fallback_wallet = if wallet_set {
        wallet.clone()
    } else if file.wallet_specified {
        file.pools
            .iter()
            .find(|item| !item.endpoint.wallet.is_empty())
            .map(|item| item.endpoint.wallet.clone())
            .unwrap_or_else(|| FOUNDATION_WALLET.to_string())
    } else if let Some(from_url) = urls.iter().find_map(|url| url_wallet(url)) {
        from_url.to_string()
    } else {
        FOUNDATION_WALLET.to_string()
    };
    let fallback_password = if password_set {
        password.clone()
    } else {
        file.pools
            .first()
            .map(|item| item.endpoint.password.clone())
            .unwrap_or_else(|| "x".to_string())
    };
    let mut pools = if urls.is_empty() && file.pools.is_empty() {
        default_pools(&fallback_wallet, &fallback_password, file.proxy.clone())
    } else if urls.is_empty() {
        file.pools
    } else {
        let mut built = Vec::new();
        for url in &urls {
            built.push(PoolSpec {
                endpoint: crate::stratum::parse_pool_url(
                    url,
                    &fallback_wallet,
                    &fallback_password,
                    force_ssl,
                )?,
                name: String::new(),
                disabled: false,
                time_limit_secs: None,
                shares_limit: None,
                trust_pool: file.trust_pool,
                proxy: file.proxy.clone(),
            });
        }
        built
    };
    if wallet_set || password_set || force_ssl {
        for spec in &mut pools {
            if wallet_set {
                spec.endpoint.wallet = wallet.clone();
            }
            if password_set {
                spec.endpoint.password = password.clone();
            }
            if force_ssl {
                spec.endpoint.ssl = true;
            }
        }
    }
    if trust_pool_set {
        for spec in &mut pools {
            spec.trust_pool = true;
        }
    }
    let trust_default = trust_pool_set || file.trust_pool;
    let proxy_default = if proxy_set {
        let proxy = parse_proxy_cfg(&proxy_text)?;
        for spec in &mut pools {
            spec.proxy = Some(proxy.clone());
        }
        Some(proxy)
    } else {
        file.proxy.clone()
    };
    if pools.is_empty() || pools.iter().all(|spec| spec.disabled) {
        return Err(log::fail(
            "config",
            "Pool URL is required; use -o stratum+tcp://wallet@host:port",
        ));
    }
    let give_up = pick(
        retries_set,
        retries,
        file.retries.unwrap_or(GiveUp::Default),
    );
    let pause = pick(
        retry_pause_set,
        Some(Duration::from_secs(retry_pause)),
        file.retry_pause.map(Duration::from_secs),
    );
    let timeout = pick(
        timeout_set,
        Some(Duration::from_secs(timeout_secs)),
        file.timeout.map(Duration::from_secs),
    );
    let time_limit = pick(time_limit_set, time_limit, file.time_limit);
    let shares_limit = pick(shares_limit_set, shares_limit, file.shares_limit);
    let mode = pick(mode_set, mode, file.mode);
    let mode_chosen = mode_set || file.mode_set;
    if lanes_width.is_some() && mode_chosen && mode.ignores_lanes_width() {
        log::warn(
            "config",
            &format!("--lanes-width is ignored with --mode {}", mode.name()),
        );
        lanes_width = None;
    }
    if lanes_width.is_some() && !cfg!(vaim_has_lanes) {
        return Err(log::fail("config", "Lanes is not in this build"));
    }
    let background = if matches!(background, Background::Off) && file.background {
        Background::Discard
    } else {
        background
    };
    let ping = if keepalive || file.keepalive {
        Some(false)
    } else if ping || file.ping {
        Some(true)
    } else {
        None
    };
    let max_cpu_temp = if max_cpu_set {
        (max_cpu_temp > 0).then_some(max_cpu_temp as f32)
    } else {
        file.max_cpu_temp
    };
    let max_gpu_temp = if max_gpu_set {
        (max_gpu_temp > 0).then_some(max_gpu_temp as f32)
    } else {
        file.max_gpu_temp
    };
    let temp_margin = if temp_margin_set {
        temp_margin as f32
    } else {
        file.temp_margin
            .unwrap_or(crate::telemetry::DEFAULT_MARGIN_C)
    };
    check_resume_margin(max_cpu_temp, max_gpu_temp, temp_margin)?;
    Ok(Cli::Run(Box::new(Config {
        pools,
        threads,
        gpus,
        control,
        control_allow,
        verbose: debug || file.debug,
        quiet: quiet || file.quiet,
        ping,
        clean_on_prevhash: clean_on_prevhash || file.clean_on_prevhash,
        submit_stale: submit_stale || file.submit_stale,
        subscribe_extranonce: !(no_extranonce || file.no_extranonce),
        give_up,
        timeout,
        pause,
        time_limit,
        shares_limit,
        mode,
        mode_set: mode_chosen,
        retune,
        lanes_width,
        background,
        default_wallet,
        opencl_platform,
        opencl_mode,
        opencl_bench,
        opencl_batch,
        cpu_priority: pick(
            cpu_priority_set,
            cpu_priority,
            file.cpu_priority.unwrap_or(crate::priority::DEFAULT),
        ),
        trust_default,
        proxy_default,
        max_cpu_temp,
        max_gpu_temp,
        temp_margin,
    })))
}

/// A margin at or above an enabled limit keeps a paused worker paused.
fn check_resume_margin(cpu: Option<f32>, gpu: Option<f32>, margin: f32) -> Result<(), String> {
    for (name, limit) in [("max-cpu-temp", cpu), ("max-gpu-temp", gpu)] {
        if let Some(limit) = limit.filter(|limit| margin >= *limit) {
            return Err(log::fail(
                "config",
                format!("temp-resume-margin {margin:.0} must be below {name} {limit:.0}"),
            ));
        }
    }
    Ok(())
}

const FOUNDATION_WALLET: &str = "REpxm9bCLMiHRNVPA9unPBWixie7uHFA5C";

fn default_cpu_count() -> usize {
    let ranked = affinity::ranked_cores().len();
    if ranked > 0 {
        return ranked;
    }
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

fn default_pools(
    wallet: &str,
    password: &str,
    proxy: Option<crate::socks::Proxy>,
) -> Vec<PoolSpec> {
    [
        ("na.luckpool.net", 3958u16),
        ("eu.luckpool.net", 3958),
        ("ap.luckpool.net", 3958),
        ("pool.verus.io", 19999),
    ]
    .into_iter()
    .map(|(host, port)| PoolSpec {
        endpoint: crate::stratum::PoolEndpoint {
            host: host.to_string(),
            port,
            ssl: true,
            wallet: wallet.to_string(),
            password: password.to_string(),
        },
        name: String::new(),
        disabled: false,
        time_limit_secs: None,
        shares_limit: None,
        trust_pool: false,
        proxy: proxy.clone(),
    })
    .collect()
}

fn url_wallet(url: &str) -> Option<&str> {
    let rest = url
        .find("://")
        .map(|index| &url[index + 3..])
        .unwrap_or(url);
    let (userinfo, _) = rest.rsplit_once('@')?;
    if userinfo.is_empty() {
        return None;
    }
    let user = match userinfo.split_once(':') {
        Some((user, _)) => user,
        None => userinfo,
    };
    if user.is_empty() {
        None
    } else {
        Some(user)
    }
}

fn url_has_wallet(url: &str) -> bool {
    url_wallet(url).is_some()
}

fn foundation_warning(wallet: &str) -> String {
    format!("No miner wallet was specified; mining to Verus Coin Foundation@{wallet}")
}

fn json_specifies_wallet(object: &Map<String, Value>) -> bool {
    if object_specifies_wallet(object) {
        return true;
    }
    let Some(list) = object.get("pools").and_then(Value::as_array) else {
        return false;
    };
    list.iter()
        .filter_map(Value::as_object)
        .any(object_specifies_wallet)
}

fn object_specifies_wallet(object: &Map<String, Value>) -> bool {
    match object.get("user") {
        Some(Value::String(value)) if !value.is_empty() => return true,
        _ => {}
    }
    match object.get("userpass") {
        Some(Value::String(value)) if value.contains(':') && !value.starts_with(':') => {
            return true;
        }
        _ => {}
    }
    matches!(object.get("url"), Some(Value::String(url)) if url_has_wallet(url))
}

fn stratum_required() -> String {
    log::fail(
        "config",
        "Stratum is required; this miner does not use getwork",
    )
}

fn reject_value(flag: &str, inline: &Option<String>) -> Result<(), String> {
    if inline.is_some() {
        return Err(log::fail("config", format!("{flag} does not take a value")));
    }
    Ok(())
}

fn split_opt(arg: &str) -> (String, Option<String>) {
    if let Some(body) = arg.strip_prefix("--") {
        if let Some((name, value)) = body.split_once('=') {
            return (format!("--{name}"), Some(value.to_string()));
        }
    }
    (arg.to_string(), None)
}

fn take_background(
    args: &[String],
    index: &mut usize,
    flag: &str,
    inline: Option<String>,
) -> Result<Background, String> {
    if let Some(value) = inline {
        *index += 1;
        return background_from_value(flag, &value);
    }
    *index += 1;
    if let Some(next) = args.get(*index) {
        if !next.starts_with('-') {
            let value = next.clone();
            *index += 1;
            return background_from_value(flag, &value);
        }
    }
    Ok(Background::Discard)
}

fn background_from_value(flag: &str, value: &str) -> Result<Background, String> {
    if value.is_empty() {
        return Err(log::fail(
            "config",
            format!("Missing value for flag={flag}"),
        ));
    }
    if value == "default" {
        Ok(Background::BesideBinary)
    } else {
        Ok(Background::Path(PathBuf::from(value)))
    }
}

/// Args for the detached child. The background flag and its path are removed
/// so the child does not detach again and does not see the path as an argument.
fn background_child_args(args: &[String]) -> Vec<String> {
    let mut kept = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let (name, inline) = split_opt(&args[index]);
        if name == "-B" || name == "--background" {
            if inline.is_some() {
                index += 1;
                continue;
            }
            index += 1;
            if args.get(index).is_some_and(|next| !next.starts_with('-')) {
                index += 1;
            }
            continue;
        }
        kept.push(args[index].clone());
        index += 1;
    }
    kept
}

fn background_log_path(background: &Background) -> Result<PathBuf, String> {
    match background {
        Background::BesideBinary => {
            let exe = std::env::current_exe().map_err(|err| {
                log::fail(
                    "main",
                    format!("Cannot find this program to place vaim.log: {err}"),
                )
            })?;
            let dir = exe.parent().ok_or_else(|| {
                log::fail(
                    "main",
                    "Cannot find the directory beside this program for vaim.log",
                )
            })?;
            Ok(dir.join("vaim.log"))
        }
        Background::Path(path) => Ok(path.clone()),
        Background::Off | Background::Discard => Err(log::fail(
            "main",
            "Background log was requested without a path",
        )),
    }
}

fn open_background_log(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| {
            log::fail(
                "main",
                format!("Cannot open background log {}: {err}", path.display()),
            )
        })
}

fn flag_value(
    args: &[String],
    index: &mut usize,
    flag: &str,
    inline: Option<String>,
) -> Result<String, String> {
    if let Some(value) = inline {
        *index += 1;
        if value.is_empty() {
            return Err(log::fail(
                "config",
                format!("Missing value for flag={flag}"),
            ));
        }
        return Ok(value);
    }
    next_value(args, index, flag)
}

fn is_ignored_switch(flag: &str) -> bool {
    matches!(
        flag,
        "--no-longpoll" | "--no-gbt" | "--benchmark" | "--hide-diff" | "--show-diff" | "--syslog"
    )
}

fn takes_value(flag: &str) -> bool {
    matches!(
        flag,
        "-c" | "--config"
            | "-o"
            | "--url"
            | "--pool"
            | "-u"
            | "--user"
            | "--wallet"
            | "-p"
            | "--pwd"
            | "--pass"
            | "--password"
            | "-O"
            | "--userpass"
            | "-a"
            | "--algo"
            | "-t"
            | "--threads"
            | "-d"
            | "--devices"
            | "-b"
            | "--api-bind"
            | "--api-allow"
            | "-r"
            | "--retries"
            | "-R"
            | "--retry-pause"
            | "-T"
            | "--timeout"
            | "--time-limit"
            | "--shares-limit"
            | "--mode"
            | "--lanes-width"
            | "--opencl-platform"
            | "--opencl-mode"
            | "--opencl-batch"
            | "--cpu-priority"
            | "--max-cpu-temp"
            | "--max-gpu-temp"
            | "--temp-resume-margin"
    )
}

fn is_ignored_value(flag: &str) -> bool {
    matches!(
        flag,
        "-i" | "--intensity"
            | "-f"
            | "--diff-factor"
            | "-m"
            | "--diff-multiplier"
            | "-s"
            | "--scantime"
            | "-N"
            | "--statsavg"
            | "-l"
            | "--lookup-gap"
            | "-L"
            | "--launch-config"
            | "--cuda-schedule"
            | "--cpu-affinity"
            | "--max-temp"
            | "--max-diff"
            | "--max-rate"
            | "--max-log-rate"
            | "--plimit"
            | "--tlimit"
            | "--led"
            | "--clocks"
            | "--pstate"
            | "--vote"
            | "--resume"
            | "--resume-temp"
            | "--resume-pause"
            | "--api-groups"
            | "--api-description"
            | "--api-mcast"
    )
}

/// `None` is `--cpu` with no count: every allowed core.
fn take_cpu(
    args: &[String],
    index: &mut usize,
    inline: Option<String>,
) -> Result<Option<usize>, String> {
    if let Some(value) = inline {
        *index += 1;
        if value.is_empty() {
            return Err(log::fail("config", "Missing value for flag=--cpu"));
        }
        return Ok(Some(check_threads(parse_threads(&value)?)?));
    }
    *index += 1;
    if let Some(next) = args.get(*index) {
        if !next.starts_with('-') {
            let value = next.clone();
            *index += 1;
            return Ok(Some(check_threads(parse_threads(&value)?)?));
        }
    }
    Ok(None)
}

fn take_gpu(
    args: &[String],
    index: &mut usize,
    inline: Option<String>,
) -> Result<DevicePick, String> {
    if let Some(value) = inline {
        *index += 1;
        return Ok(DevicePick::List(parse_gpu_list(&value)?));
    }
    *index += 1;
    if let Some(next) = args.get(*index) {
        if is_gpu_list(next) {
            let list = parse_gpu_list(next)?;
            *index += 1;
            return Ok(DevicePick::List(list));
        }
        if !next.starts_with('-') {
            return Err(log::fail(
                "config",
                format!(
                    "Device name value={next} is not a device index; use indexes such as 0,1,3-5"
                ),
            ));
        }
    }
    Ok(DevicePick::Bare)
}

fn ensure_verus(name: &str, where_: &str) -> Result<(), String> {
    if name.eq_ignore_ascii_case("verus") {
        Ok(())
    } else {
        Err(log::fail(
            "config",
            format!("{where_} algo {name} is not verus"),
        ))
    }
}

fn split_userpass(value: &str, label: &str) -> Result<(String, String), String> {
    match value.split_once(':') {
        Some((user, pass)) if !user.is_empty() => Ok((user.to_string(), pass.to_string())),
        _ => Err(log::fail(
            "config",
            format!("{label} needs a wallet and a colon, as in wallet:password"),
        )),
    }
}

fn parse_retries(value: &str) -> Result<GiveUp, String> {
    let parsed: i64 = value.parse().map_err(|_| {
        log::fail(
            "config",
            format!("Invalid retries value={value}; pass -1 or a number from 0 up"),
        )
    })?;
    give_up_from_i64(parsed, "retries")
}

fn give_up_from_i64(value: i64, name: &str) -> Result<GiveUp, String> {
    if value == -1 {
        Ok(GiveUp::Forever)
    } else if value >= 0 && value <= i64::from(u32::MAX) {
        Ok(GiveUp::After(value as u32))
    } else {
        Err(log::fail(
            "config",
            format!("Invalid {name} value={value}; pass -1 or a number from 0 up"),
        ))
    }
}

fn parse_seconds(value: &str, flag: &str) -> Result<u64, String> {
    value.parse().map_err(|_| {
        log::fail(
            "config",
            format!("Invalid {flag} value={value}; pass a whole number of seconds"),
        )
    })
}

fn load_file(path: Option<&str>, urls_empty: bool) -> Result<FileDefaults, String> {
    if let Some(path) = path {
        let text = read_config_source(path)?;
        return load_config_text(&text);
    }
    if !urls_empty {
        return Ok(FileDefaults::empty());
    }
    let Some(path) = default_config_path() else {
        return Ok(FileDefaults::empty());
    };
    let text = std::fs::read_to_string(&path).map_err(|_| {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("config");
        log::fail("config", format!("Cannot read {name} beside this program"))
    })?;
    load_config_text(&text)
}

/// Prefer `config.json` beside the binary, then the file `ccminer.conf`.
fn default_config_path() -> Option<std::path::PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    for name in ["config.json", "ccminer.conf"] {
        let path = dir.join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn read_config_source(source: &str) -> Result<String, String> {
    if source.contains("://") {
        if !(source.starts_with("http://") || source.starts_with("https://")) {
            return Err(log::fail(
                "config",
                "Config URL must start with http:// or https://",
            ));
        }
        return fetch_config(source, 0);
    }
    std::fs::read_to_string(source).map_err(|_| {
        log::fail(
            "config",
            "Cannot read the config file; pass -c with a JSON file",
        )
    })
}

/// One connect or one read. The whole fetch, including redirects, stops at the deadline.
const CONFIG_IO: Duration = Duration::from_secs(10);
const CONFIG_DEADLINE: Duration = Duration::from_secs(20);

fn fetch_config(url: &str, redirects: u8) -> Result<String, String> {
    fetch_config_until(url, redirects, Instant::now() + CONFIG_DEADLINE)
}

fn config_has_line_break(value: &str) -> bool {
    value.bytes().any(|byte| byte == b'\r' || byte == b'\n')
}

fn fetch_config_until(url: &str, redirects: u8, deadline: Instant) -> Result<String, String> {
    if config_has_line_break(url) {
        return Err(log::fail("config", "Config URL contains a line break"));
    }
    if Instant::now() >= deadline {
        return Err(log::fail("config", "Config URL timed out"));
    }
    if redirects > 2 {
        return Err(log::fail("config", "Config URL redirected too many times"));
    }
    let tls = url.starts_with("https://");
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let (hostport, path) = match rest.split_once('/') {
        Some((host, path)) => (host, format!("/{path}")),
        None => (rest, "/".to_string()),
    };
    if hostport.is_empty() {
        return Err(log::fail("config", "Config URL is missing a host"));
    }
    let (host, port_text) = crate::stratum::split_host_port(hostport)
        .map_err(|_| log::fail("config", "Config URL is missing a host"))?;
    let port = if let Some(port_text) = port_text {
        port_text
            .parse::<u16>()
            .map_err(|_| log::fail("config", format!("Invalid config port value={port_text}")))?
    } else if tls {
        443
    } else {
        80
    };
    let bytes = http_exchange(host, port, &path, tls, deadline)?;
    let text = String::from_utf8_lossy(&bytes);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| log::fail("config", "Config URL returned a response with no body"))?;
    let status = head.lines().next().unwrap_or("");
    let code = status.split_whitespace().nth(1).unwrap_or("");
    if matches!(code, "301" | "302" | "303" | "307" | "308") {
        let location = head
            .lines()
            .skip(1)
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("location")
                    .then(|| value.trim().to_string())
            })
            .ok_or_else(|| log::fail("config", "Config URL redirected without an address"))?;
        if config_has_line_break(&location) {
            return Err(log::fail(
                "config",
                "Config URL redirect contains a line break",
            ));
        }
        if url.starts_with("https://") && location.starts_with("http://") {
            return Err(log::fail(
                "config",
                "Config URL redirected from https to http",
            ));
        }
        if !(location.starts_with("http://") || location.starts_with("https://")) {
            return Err(log::fail(
                "config",
                "Config URL redirected without an http address",
            ));
        }
        return fetch_config_until(&location, redirects + 1, deadline);
    }
    if code != "200" {
        return Err(log::fail(
            "config",
            format!("Config URL returned status={code}"),
        ));
    }
    Ok(body.to_string())
}

fn config_budget(deadline: Instant) -> Result<Duration, String> {
    let now = Instant::now();
    if now >= deadline {
        return Err(log::fail("config", "Config URL timed out"));
    }
    let left = deadline.saturating_duration_since(now);
    if left.is_zero() {
        return Err(log::fail("config", "Config URL timed out"));
    }
    Ok(left.min(CONFIG_IO))
}

// The pool stack is ring. aws-lc-rs is not a dependency. rustls 0.23.48 marks
// this provider deprecated because it has no post-quantum key exchange.
#[allow(deprecated)]
fn tls_provider() -> Arc<CryptoProvider> {
    Arc::new(crypto::ring::default_provider())
}

/// Accepts any certificate and hostname. Handshake signatures are still checked.
#[derive(Debug)]
struct AcceptAnyServerCerts {
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for AcceptAnyServerCerts {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn verified_tls_config() -> Result<Arc<ClientConfig>, String> {
    let loaded = rustls_native_certs::load_native_certs();
    if loaded.certs.is_empty() {
        let detail = match loaded.errors.first() {
            Some(err) => err.to_string(),
            None => "the system store has no certificates".to_string(),
        };
        return Err(detail);
    }
    let mut roots = RootCertStore::empty();
    roots.add_parsable_certificates(loaded.certs);
    if roots.roots.is_empty() {
        return Err("the system store has no usable certificates".to_string());
    }
    let config = ClientConfig::builder_with_provider(tls_provider())
        .with_protocol_versions(rustls::DEFAULT_VERSIONS)
        .map_err(|err| err.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

fn pool_tls_config() -> Result<Arc<ClientConfig>, String> {
    let provider = tls_provider();
    let verifier = Arc::new(AcceptAnyServerCerts {
        provider: Arc::clone(&provider),
    });
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(rustls::DEFAULT_VERSIONS)
        .map_err(|err| err.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

fn tls_handshake<F>(
    config: Arc<ClientConfig>,
    host: &str,
    mut tcp: TcpStream,
    mut stop: F,
) -> Result<StreamOwned<ClientConnection, TcpStream>, String>
where
    F: FnMut() -> bool,
{
    let name = ServerName::try_from(host)
        .map_err(|err| err.to_string())?
        .to_owned();
    let mut conn = ClientConnection::new(config, name).map_err(|err| err.to_string())?;
    while conn.is_handshaking() {
        if stop() {
            return Err("stopped during TLS handshake".into());
        }
        if let Err(err) = conn.complete_io(&mut tcp) {
            if stop() {
                return Err("stopped during TLS handshake".into());
            }
            return Err(err.to_string());
        }
    }
    Ok(StreamOwned::new(conn, tcp))
}

fn http_exchange(
    host: &str,
    port: u16,
    path: &str,
    tls: bool,
    deadline: Instant,
) -> Result<Vec<u8>, String> {
    let addrs = (host, port).to_socket_addrs().map_err(|err| {
        log::fail(
            "config",
            format!("Cannot resolve config host={host}: {err}"),
        )
    })?;
    let mut last = log::fail("config", format!("Cannot resolve config host={host}"));
    let mut tried = false;
    for addr in addrs {
        tried = true;
        match http_exchange_one(host, port, path, tls, &addr, deadline) {
            Ok(body) => return Ok(body),
            Err(err) => last = err,
        }
    }
    if !tried {
        return Err(log::fail(
            "config",
            format!("Cannot resolve config host={host}"),
        ));
    }
    Err(last)
}

fn config_host_header(host: &str, port: u16, tls: bool) -> String {
    let shown = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    if (!tls && port == 80) || (tls && port == 443) {
        shown
    } else {
        format!("{shown}:{port}")
    }
}

fn http_exchange_one(
    host: &str,
    port: u16,
    path: &str,
    tls: bool,
    addr: &SocketAddr,
    deadline: Instant,
) -> Result<Vec<u8>, String> {
    let budget = config_budget(deadline)?;
    let mut tcp = TcpStream::connect_timeout(addr, budget).map_err(|err| {
        if err.kind() == std::io::ErrorKind::TimedOut && budget < CONFIG_IO {
            log::fail("config", "Config URL timed out")
        } else {
            log::fail("config", format!("Cannot connect to the config URL: {err}"))
        }
    })?;
    let budget = config_budget(deadline)?;
    tcp.set_read_timeout(Some(budget)).ok();
    tcp.set_write_timeout(Some(budget)).ok();
    let host_header = config_host_header(host, port, tls);
    if config_has_line_break(path)
        || config_has_line_break(host)
        || config_has_line_break(&host_header)
    {
        return Err(log::fail("config", "Config URL contains a line break"));
    }
    let request = format!(
        "GET {path} HTTP/1.0\r\nHost: {host_header}\r\nConnection: close\r\nUser-Agent: {AGENT}\r\n\r\n"
    );
    if tls {
        let config = verified_tls_config()
            .map_err(|err| log::fail("config", format!("Cannot build the TLS connector: {err}")))?;
        let mut stream = tls_handshake(config, host, tcp, || false).map_err(|err| {
            log::fail(
                "config",
                format!("Cannot start TLS for the config URL: {err}"),
            )
        })?;
        stream
            .write_all(request.as_bytes())
            .map_err(|err| log::fail("config", format!("Cannot send the config request: {err}")))?;
        read_limited(&mut stream, deadline, budget)
    } else {
        tcp.write_all(request.as_bytes())
            .map_err(|err| log::fail("config", format!("Cannot send the config request: {err}")))?;
        read_limited(&mut tcp, deadline, budget)
    }
}

fn read_limited(
    reader: &mut impl Read,
    deadline: Instant,
    budget: Duration,
) -> Result<Vec<u8>, String> {
    const CAP: usize = 1_048_576;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut probe = [0u8; 1];
    loop {
        if Instant::now() >= deadline {
            return Err(log::fail("config", "Config URL timed out"));
        }
        let at_cap = buf.len() >= CAP;
        let read = if at_cap {
            reader.read(&mut probe)
        } else {
            let room = CAP - buf.len();
            let count = room.min(chunk.len());
            reader.read(&mut chunk[..count])
        };
        match read {
            Ok(0) => break,
            Ok(size) if !at_cap => buf.extend_from_slice(&chunk[..size]),
            Ok(_) => return Err(log::fail("config", "Config URL is larger than 1 MiB")),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                if buf.is_empty() {
                    return Err(log::fail(
                        "config",
                        format!("Cannot read the config URL: {err}"),
                    ));
                }
                break;
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::TimedOut
                    || err.kind() == std::io::ErrorKind::WouldBlock =>
            {
                if budget < CONFIG_IO || Instant::now() >= deadline {
                    return Err(log::fail("config", "Config URL timed out"));
                }
                return Err(log::fail(
                    "config",
                    format!("Cannot read the config URL: {err}"),
                ));
            }
            Err(err)
                if err
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("close_notify") =>
            {
                if buf.is_empty() {
                    return Err(log::fail(
                        "config",
                        format!("Cannot read the config URL: {err}"),
                    ));
                }
                break;
            }
            Err(err) => {
                return Err(log::fail(
                    "config",
                    format!("Cannot read the config URL: {err}"),
                ))
            }
        }
    }
    Ok(buf)
}

fn parse_threads(value: &str) -> Result<usize, String> {
    value.parse().map_err(|_| {
        log::fail(
            "config",
            format!("Invalid thread count value={value}; pass --cpu or -t with a whole number"),
        )
    })
}

fn check_threads(parsed: usize) -> Result<usize, String> {
    if parsed == 0 {
        return Err(log::fail("config", "Thread count must be at least 1"));
    }
    Ok(parsed)
}

fn load_config_text(text: &str) -> Result<FileDefaults, String> {
    let value: Value = serde_json::from_str(text).map_err(|_| {
        log::fail(
            "config",
            "Config file is not a JSON object; pass -c with a JSON object",
        )
    })?;
    let Some(object) = value.as_object() else {
        return Err(log::fail(
            "config",
            "Config file is not a JSON object; pass -c with a JSON object",
        ));
    };
    if let Some(algo) = object.get("algo") {
        if !algo.is_null() {
            let name = algo
                .as_str()
                .ok_or_else(|| log::fail("config", "Config algo must be a string"))?;
            ensure_verus(name, "Config")?;
        }
    }
    let (top_user, top_pass) = credentials(object, "", "x", "Config")?;
    let top_name = object.get("name").and_then(Value::as_str).unwrap_or("");
    let top_disabled = match object.get("disabled") {
        None | Some(Value::Null) => false,
        Some(value) => flag_on(value, "Config disabled")?,
    };
    let global_trust = json_switch(object, "trust-pool")?;
    let global_proxy = json_proxy(object)?;
    let pools = if let Some(list) = object.get("pools") {
        if list.is_null() {
            single_pool(
                object,
                &top_user,
                &top_pass,
                top_name,
                top_disabled,
                global_trust,
                global_proxy.clone(),
            )?
        } else {
            let Some(entries) = list.as_array() else {
                return Err(log::fail("config", "Config pools must be a list"));
            };
            if entries.is_empty() {
                single_pool(
                    object,
                    &top_user,
                    &top_pass,
                    top_name,
                    top_disabled,
                    global_trust,
                    global_proxy.clone(),
                )?
            } else {
                let mut pools = Vec::new();
                for (index, entry) in entries.iter().enumerate() {
                    let Some(item) = entry.as_object() else {
                        return Err(log::fail(
                            "config",
                            format!("Config pool {index} is not an object"),
                        ));
                    };
                    if let Some(algo) = item.get("algo") {
                        if !algo.is_null() {
                            let name = algo.as_str().ok_or_else(|| {
                                log::fail(
                                    "config",
                                    format!("Config pool {index} algo must be a string"),
                                )
                            })?;
                            ensure_verus(name, &format!("Config pool {index}"))?;
                        }
                    }
                    pools.push(pool_from_object(
                        item,
                        &top_user,
                        &top_pass,
                        index,
                        global_trust,
                        &global_proxy,
                    )?);
                }
                pools
            }
        }
    } else {
        single_pool(
            object,
            &top_user,
            &top_pass,
            top_name,
            top_disabled,
            global_trust,
            global_proxy.clone(),
        )?
    };
    if pools.len() > crate::state::POOL_CAP {
        return Err(log::fail(
            "config",
            format!(
                "Config pool list has {} entries; the limit is {}",
                pools.len(),
                crate::state::POOL_CAP
            ),
        ));
    }
    let mut defaults = FileDefaults::empty();
    defaults.pools = pools;
    defaults.wallet_specified = json_specifies_wallet(object);
    defaults.devices = json_devices(object)?;
    defaults.cpu = json_cpu_count(object)?;
    defaults.api_bind = json_bind(object)?;
    if let Some(text) = object.get("api-allow").and_then(Value::as_str) {
        defaults.api_allow = control::parse_allow(text)?;
    }
    defaults.debug = json_switch(object, "debug")? || json_switch(object, "protocol-dump")?;
    defaults.quiet = json_switch(object, "quiet")?;
    defaults.retries = match object.get("retries") {
        None | Some(Value::Null) => None,
        Some(value) => Some(give_up_from_i64(json_i64(value, "retries")?, "retries")?),
    };
    defaults.retry_pause = match object.get("retry-pause") {
        None | Some(Value::Null) => None,
        Some(value) => Some(json_u64(value, "retry-pause")?),
    };
    defaults.timeout = match object.get("timeout") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let secs = json_u64(value, "timeout")?;
            if secs == 0 {
                return Err(log::fail(
                    "config",
                    "Config timeout must be at least 1 second",
                ));
            }
            Some(secs)
        }
    };
    defaults.time_limit = optional_count(object.get("time-limit"), "time-limit")?;
    defaults.shares_limit = optional_count(object.get("shares-limit"), "shares-limit")?;
    defaults.submit_stale = json_switch(object, "submit-stale")?;
    defaults.no_extranonce = json_switch(object, "no-extranonce")?;
    defaults.no_stratum = json_switch(object, "no-stratum")?;
    defaults.clean_on_prevhash = json_switch(object, "clean-on-prevhash")?;
    defaults.ping = json_switch(object, "ping")?;
    defaults.keepalive = json_switch(object, "keep-alive")?;
    defaults.background = json_switch(object, "background")?;
    defaults.opencl_platform = json_text(object, "opencl-platform")?;
    defaults.opencl_mode = json_opencl_mode(object)?;
    defaults.opencl_bench = json_switch(object, "opencl-bench")?;
    defaults.opencl_batch = json_opencl_batch(object)?;
    defaults.cpu_priority = json_cpu_priority(object)?;
    defaults.trust_pool = global_trust;
    defaults.proxy = global_proxy;
    defaults.max_cpu_temp = json_temp_limit(object, "max-cpu-temp")?;
    defaults.max_gpu_temp = json_temp_limit(object, "max-gpu-temp")?;
    defaults.temp_margin = json_temp_margin(object)?;
    let (mode, mode_set) = json_mode(object)?;
    defaults.mode = mode;
    defaults.mode_set = mode_set;
    Ok(defaults)
}

fn parse_temp_c(value: &str, flag: &str) -> Result<u64, String> {
    let parsed: u64 = value.parse().map_err(|_| {
        log::fail(
            "config",
            format!("Invalid {flag} value={value}; pass a whole number from 0 to 125"),
        )
    })?;
    if parsed > 125 {
        return Err(log::fail(
            "config",
            format!("Invalid {flag} value={value}; pass a whole number from 0 to 125"),
        ));
    }
    Ok(parsed)
}

fn json_temp_limit(object: &Map<String, Value>, name: &str) -> Result<Option<f32>, String> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let degrees = json_u64(value, name)?;
            if degrees > 125 {
                return Err(log::fail(
                    "config",
                    format!("Config {name} must be a whole number from 0 to 125"),
                ));
            }
            Ok((degrees > 0).then_some(degrees as f32))
        }
    }
}

fn json_temp_margin(object: &Map<String, Value>) -> Result<Option<f32>, String> {
    match object.get("temp-resume-margin") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let degrees = json_u64(value, "temp-resume-margin")?;
            if degrees > 125 {
                return Err(log::fail(
                    "config",
                    "Config temp-resume-margin must be a whole number from 0 to 125",
                ));
            }
            Ok(Some(degrees as f32))
        }
    }
}

fn json_cpu_priority(object: &Map<String, Value>) -> Result<Option<u8>, String> {
    match object.get("cpu-priority") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let Some(level) = number.as_u64().filter(|level| *level <= 5) else {
                return Err(log::fail(
                    "config",
                    "Config cpu-priority must be a whole number from 0 to 5",
                ));
            };
            Ok(Some(level as u8))
        }
        Some(_) => Err(log::fail(
            "config",
            "Config cpu-priority must be a whole number from 0 to 5",
        )),
    }
}

fn json_mode(object: &Map<String, Value>) -> Result<(HashMode, bool), String> {
    match object.get("mode") {
        None | Some(Value::Null) => Ok((HashMode::stock(), false)),
        Some(Value::String(text)) => Ok((parse_mode(text)?, true)),
        Some(_) => Err(log::fail(
            "config",
            format!("Config mode must be {}", hash::mode_choices()),
        )),
    }
}

/// Hasher settings for one CPU worker.
#[derive(Clone, Copy)]
struct CpuPlan {
    mode: hash::CpuMode,
    lanes_width: u32,
}

impl CpuPlan {
    fn of(mode: hash::CpuMode, width: u32) -> Self {
        Self {
            mode,
            lanes_width: if mode.is_lanes() { width } else { 0 },
        }
    }

    fn stock() -> Self {
        Self::of(hash::CpuMode::stock(), 0)
    }
}

fn plan_for(mode: hash::CpuMode, width: u32) -> CpuPlan {
    CpuPlan::of(mode, width)
}

/// A worker whose core is not in a cluster takes `fallback`. A pinned
/// worker keeps the mode already stored. Stock is a measured choice, not
/// the value left for a worker the loop skipped.
fn cover_unpinned(
    plans: Vec<Option<CpuPlan>>,
    fallback: hash::CpuMode,
    lanes_widths: &[Option<u32>],
) -> Vec<CpuPlan> {
    plans
        .into_iter()
        .enumerate()
        .map(|(worker, plan)| {
            if let Some(plan) = plan {
                return plan;
            }
            let width = if fallback.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plan_for(fallback, width)
        })
        .collect()
}

fn empty_pace() -> hash::ClusterPace {
    hash::ClusterPace::empty()
}

fn record_of(cores: &str, pace: &hash::ClusterPace, pick: &hash::ClusterPick) -> tune::Record {
    tune::Record {
        cores: cores.to_string(),
        mode: pick.mode,
        rates: pace.timed(),
        line: pick.line.clone(),
    }
}

/// Width for each CPU worker. A set `--lanes-width` fills every seat,
/// including workers that are not pinned. Otherwise lanes mode and an
/// unset mode keep the L2 widths.
fn lanes_width_list(config: &Config, pin_to: &[affinity::Core]) -> Vec<Option<u32>> {
    if config.threads == 0 {
        return Vec::new();
    }
    if let Some(width) = config.lanes_width {
        return vec![Some(width); config.threads];
    }
    let explicit_lanes = config.mode_set && config.mode.is_lanes();
    if explicit_lanes || !config.mode_set {
        affinity::lanes_widths(pin_to)
    } else {
        Vec::new()
    }
}

fn lanes_all(threads: usize, lanes_widths: &[Option<u32>]) -> Vec<CpuPlan> {
    (0..threads)
        .map(|index| {
            let width = lanes_widths.get(index).copied().flatten().unwrap_or(0);
            CpuPlan::of(
                hash::CpuMode::lanes().unwrap_or_else(hash::CpuMode::stock),
                width,
            )
        })
        .collect()
}

fn apply_records(
    records: &[tune::Record],
    clusters: &[affinity::CoreCluster],
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
    threads: usize,
) -> Vec<CpuPlan> {
    if clusters.is_empty() {
        let Some(record) = records.first() else {
            return vec![CpuPlan::stock(); threads];
        };
        log::info("hash", &record.line);
        let width = lanes_widths.first().copied().flatten().unwrap_or(0);
        return vec![plan_for(record.mode, width); threads];
    }
    let mut plans = vec![None; threads];
    for (cluster, record) in clusters.iter().zip(records) {
        log::info("hash", &record.line);
        for (worker, core) in pin_to.iter().enumerate() {
            if worker >= plans.len() || !cluster.ids.contains(&core.id) {
                continue;
            }
            let width = if record.mode.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plans[worker] = Some(plan_for(record.mode, width));
        }
    }
    let fallback = records
        .first()
        .map(|record| record.mode)
        .unwrap_or_else(hash::CpuMode::stock);
    cover_unpinned(plans, fallback, lanes_widths)
}

/// Two counted passes, so a mode that runs first in one pass runs second
/// in the other. Each pass uses the full probe window.
const CLUSTER_ROUNDS: usize = 2;
const CLUSTER_WARMUP: Duration = Duration::from_millis(20);

fn log_probe(cores: &str, round: usize, kind: hash::CpuMode, sample: (u64, u64), threads: usize) {
    log::info(
        "hash",
        &format!(
            "CPU probe cores={cores} round={round} kind={} hashes={} us={} threads={threads}",
            kind.name(),
            sample.0,
            sample.1
        ),
    );
}

/// One line when a mode's self-check fails. Same shape as `CPU hash mode=single`.
fn mode_check_failed(mode: hash::CpuMode, cpu: usize, part: u32) -> String {
    if part == 0 {
        format!("CPU hash mode={} check failed", mode.name())
    } else {
        format!(
            "CPU hash mode={} check failed cpu={cpu} part=0x{part:x}",
            mode.name()
        )
    }
}

fn log_mode_check_failed(mode: hash::CpuMode, cpu: usize, part: u32) {
    static LOGGED: [AtomicBool; hash::MAX_MODES] =
        [const { AtomicBool::new(false) }; hash::MAX_MODES];
    let slot = mode.index();
    if slot >= hash::MAX_MODES || LOGGED[slot].swap(true, Ordering::AcqRel) {
        return;
    }
    log::info("hash", &mode_check_failed(mode, cpu, part));
}

fn kind_order(kinds: &[hash::CpuMode], round: usize) -> Vec<hash::CpuMode> {
    let mut order = kinds.to_vec();
    if round % 2 == 1 {
        order.reverse();
    }
    order
}

fn add_rounds(
    sums: &mut PaceSum,
    kinds: &[hash::CpuMode],
    label: &str,
    workers: usize,
    mut sample: impl FnMut(hash::CpuMode) -> Option<(u64, u64)>,
) {
    for round in 0..CLUSTER_ROUNDS {
        for kind in kind_order(kinds, round) {
            if let Some(sample) = sample(kind) {
                log_probe(label, round, kind, sample, workers);
                sums.add(kind, sample);
            }
        }
    }
}

struct PaceSum {
    samples: Vec<(u64, u64)>,
}

impl PaceSum {
    fn new() -> Self {
        Self {
            samples: vec![(0, 0); hash::mode_count()],
        }
    }

    fn add(&mut self, kind: hash::CpuMode, sample: (u64, u64)) {
        let Some(slot) = self.samples.get_mut(kind.index()) else {
            return;
        };
        slot.0 = slot.0.saturating_add(sample.0);
        slot.1 = slot.1.saturating_add(sample.1);
    }

    fn pace(&self) -> hash::ClusterPace {
        let mut pace = hash::ClusterPace::empty();
        for (index, sample) in self.samples.iter().copied().enumerate() {
            let Some(mode) = hash::CpuMode::from_code(index as u8) else {
                continue;
            };
            pace.record(mode, sample);
        }
        pace
    }
}

fn empty_pick(cores: &str) -> hash::ClusterPick {
    hash::choose_cluster(cores, &empty_pace())
}

fn warm_meter(meter: &mut hash::ClusterMeter, kinds: &[hash::CpuMode]) {
    for kind in kinds {
        let _ = meter.warm(*kind, CLUSTER_WARMUP);
    }
}

/// One plan per CPU worker. An unset mode reuses `vaim-tune.txt` when the
/// CPU, layout, worker count, version, and target still match. Otherwise it
/// times each cluster. An explicit mode skips that measurement. A sample
/// that cannot run keeps stock. A set mode does not rewrite the file.
fn cpu_plans(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, String> {
    let threads = config.threads;
    if threads == 0 {
        return Ok(Vec::new());
    }
    if config.mode_set {
        return explicit_plans(config, pin_to, lanes_widths);
    }
    if !hash::lanes_can_run() && !hash::single_can_run() {
        log::info("hash", "CPU hash mode=stock");
        return Ok(vec![CpuPlan::stock(); threads]);
    }
    Ok(reuse_or_measure(config, pin_to, lanes_widths))
}

fn explicit_plans(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, String> {
    let threads = config.threads;
    match config.mode {
        HashMode::Portable => {
            log::info("hash", "CPU hash mode=portable");
            Ok(vec![CpuPlan::stock(); threads])
        }
        HashMode::SingleFallback => {
            log::info("hash", "CPU hash mode=single");
            Ok(vec![CpuPlan::stock(); threads])
        }
        HashMode::Cpu(mode) => explicit_mode(mode, pin_to, threads, lanes_widths),
    }
}

fn explicit_mode(
    mode: hash::CpuMode,
    pin_to: &[affinity::Core],
    threads: usize,
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, String> {
    if !hash::kernel_ready(mode) {
        let (cpu, part) = pin_to
            .first()
            .map(|core| (core.id, core.part()))
            .unwrap_or((0, 0));
        return Err(log::fail("hash", mode_check_failed(mode, cpu, part)));
    }
    log::info("hash", &format!("CPU hash mode={}", mode.name()));
    if mode.is_lanes() {
        Ok(lanes_all(threads, lanes_widths))
    } else {
        Ok(vec![CpuPlan::of(mode, 0); threads])
    }
}

/// Unset mode. Reuse a matching file, or measure and save.
fn reuse_or_measure(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Vec<CpuPlan> {
    let mut clusters = affinity::worker_clusters(pin_to);
    if let Some(width) = config.lanes_width {
        for cluster in &mut clusters {
            cluster.width = Some(width);
        }
    }
    if !config.retune {
        match tune::load(config.threads, &clusters) {
            tune::Loaded::Ready(records) if saved_kernels_ok(&records, &clusters) => {
                log::info("hash", "CPU tune source=saved");
                return apply_records(&records, &clusters, pin_to, lanes_widths, config.threads);
            }
            tune::Loaded::Ready(_) => {
                log::info("hash", "CPU tune file does not match these modes");
            }
            tune::Loaded::Missing => {}
            tune::Loaded::Unusable(message) => log::warn("hash", message),
        }
    }
    let fallback = config.lanes_width.unwrap_or(0);
    let (plans, records) = cluster_plans(config.threads, pin_to, lanes_widths, &clusters, fallback);
    let source = if records.iter().all(direct_record) {
        "core"
    } else {
        "measured"
    };
    log::info("hash", &format!("CPU tune source={source}"));
    if config.lanes_width.is_some() {
        log::info("hash", "CPU tune file not written");
    } else {
        tune::store(config.threads, &clusters, &records);
    }
    plans
}

/// Every cluster took its assigned core kernel, so no probe ran.
fn direct_record(record: &tune::Record) -> bool {
    record.rates.is_empty() && record.mode.has_parts()
}

/// A saved pick for an exact core must name that core's kernel. A mode
/// with a self-check is kept only when that check still passes.
fn saved_kernels_ok(records: &[tune::Record], clusters: &[affinity::CoreCluster]) -> bool {
    let ready = hash::kernel_ready;
    if clusters.is_empty() {
        return records.first().is_some_and(|record| ready(record.mode));
    }
    if records.len() != clusters.len() {
        return false;
    }
    clusters.iter().zip(records).all(|(cluster, record)| {
        if !ready(record.mode) {
            return false;
        }
        match hash::assigned_kernel(cluster.part) {
            Some(kernel) => record.mode == kernel,
            None => true,
        }
    })
}

/// Workers take `ready` after open, then one `start`/`finish` pair per window.
/// A worker that cannot pin still takes both, or the coordinator waits forever.
struct ProbeShare {
    ready: Barrier,
    start: Barrier,
    finish: Barrier,
    stop: AtomicBool,
    totals: AtomicU64,
    skipped: AtomicUsize,
    failed: AtomicUsize,
    quit: AtomicBool,
    kind_code: AtomicU8,
}

impl ProbeShare {
    fn new(workers: usize) -> Self {
        let places = workers + 1;
        Self {
            ready: Barrier::new(places),
            start: Barrier::new(places),
            finish: Barrier::new(places),
            stop: AtomicBool::new(false),
            totals: AtomicU64::new(0),
            skipped: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            kind_code: AtomicU8::new(0),
        }
    }
}

fn pinned_session(core: affinity::Core, width: u32, share: &ProbeShare) {
    let pinned = affinity::on_core(core, || {
        let meter = match hash::ClusterMeter::open(width) {
            Ok(meter) => Some(meter),
            Err(_) => {
                share.failed.fetch_add(1, Ordering::Release);
                None
            }
        };
        worker_loop(share, meter);
    });
    if pinned.is_err() {
        share.failed.fetch_add(1, Ordering::Release);
        worker_loop(share, None);
    }
}

fn worker_loop(share: &ProbeShare, mut meter: Option<hash::ClusterMeter>) {
    share.ready.wait();
    loop {
        share.start.wait();
        if share.quit.load(Ordering::Acquire) {
            share.finish.wait();
            break;
        }
        let kind = hash::CpuMode::from_code(share.kind_code.load(Ordering::Acquire));
        let ran = match (meter.as_mut(), kind) {
            (Some(meter), Some(kind)) => meter.drive(kind, &share.stop, &share.totals),
            _ => false,
        };
        if !ran {
            share.skipped.fetch_add(1, Ordering::Release);
        }
        share.finish.wait();
    }
}

fn release_workers(share: &ProbeShare) {
    share.quit.store(true, Ordering::Release);
    share.stop.store(true, Ordering::Release);
    share.start.wait();
    share.finish.wait();
}

fn run_window(
    share: &ProbeShare,
    workers: usize,
    kind: hash::CpuMode,
    min_hashes: u64,
    min_time: Duration,
    max_time: Duration,
) -> (u64, u64, usize) {
    share.totals.store(0, Ordering::Release);
    share.skipped.store(0, Ordering::Release);
    share.stop.store(false, Ordering::Release);
    share.kind_code.store(kind.code(), Ordering::Release);
    share.start.wait();
    let started = Instant::now();
    loop {
        let elapsed = started.elapsed();
        let hashes = share.totals.load(Ordering::Acquire);
        let skipped = share.skipped.load(Ordering::Acquire);
        if skipped == workers
            || elapsed >= max_time
            || (hashes >= min_hashes && elapsed >= min_time)
        {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    share.stop.store(true, Ordering::Release);
    share.finish.wait();
    let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let hashes = share.totals.load(Ordering::Acquire);
    let skipped = share.skipped.load(Ordering::Acquire);
    (hashes, micros, skipped)
}

/// Warm once, then time two rounds. One thread per core, one combined line.
fn time_cluster(
    cores: &[affinity::Core],
    width: u32,
    kinds: &[hash::CpuMode],
    label: &str,
) -> Result<PaceSum, ()> {
    let workers = cores.len();
    if workers == 0 {
        return Err(());
    }
    let share = ProbeShare::new(workers);
    thread::scope(|scope| {
        for core in cores {
            let share = &share;
            scope.spawn(move || pinned_session(*core, width, share));
        }
        share.ready.wait();
        if share.failed.load(Ordering::Acquire) > 0 {
            release_workers(&share);
            return Err(());
        }
        for kind in kinds {
            let _ = run_window(&share, workers, *kind, 0, CLUSTER_WARMUP, CLUSTER_WARMUP);
        }
        let mut sums = PaceSum::new();
        add_rounds(&mut sums, kinds, label, workers, |kind| {
            let (hashes, micros, skipped) = run_window(
                &share,
                workers,
                kind,
                hash::PROBE_HASHES,
                hash::PROBE_MIN,
                hash::PROBE_MAX,
            );
            (skipped == 0 && hashes > 0 && micros > 0).then_some((hashes, micros))
        });
        release_workers(&share);
        Ok(sums)
    })
}

fn cluster_plans(
    threads: usize,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
    clusters: &[affinity::CoreCluster],
    fallback_width: u32,
) -> (Vec<CpuPlan>, Vec<tune::Record>) {
    if clusters.is_empty() {
        let (pick, pace) = measure_unpinned(fallback_width);
        log::info("hash", &pick.line);
        let record = record_of("unpinned", &pace, &pick);
        return (
            vec![plan_for(pick.mode, fallback_width); threads],
            vec![record],
        );
    }
    let mut logged = false;
    let mut plans = vec![None; threads];
    let mut records = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let label = cluster
            .ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let assigned = hash::assigned_kernel(cluster.part);
        let direct = match assigned {
            Some(mode) if kernel_ok(mode, cluster) => Some(mode),
            _ => None,
        };
        let (pace, pick) = if let Some(mode) = direct {
            (empty_pace(), hash::direct_pick(&label, mode))
        } else {
            if !logged {
                log::info("hash", "Measuring CPU hash mode...");
                logged = true;
            }
            let cores = affinity::probe_cores(cluster, pin_to);
            let width = cluster.width.unwrap_or(0);
            let kinds = probe_kinds(assigned, cluster);
            let pace = match time_cluster(&cores, width, &kinds, &label) {
                Ok(sums) => sums.pace(),
                Err(()) => empty_pace(),
            };
            let pick = hash::choose_cluster(&label, &pace);
            (pace, pick)
        };
        log::info("hash", &pick.line);
        records.push(record_of(&label, &pace, &pick));
        for (worker, core) in pin_to.iter().enumerate() {
            if worker >= plans.len() || !cluster.ids.contains(&core.id) {
                continue;
            }
            let width = if pick.mode.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plans[worker] = Some(plan_for(pick.mode, width));
        }
    }
    let fallback = records
        .first()
        .map(|record| record.mode)
        .unwrap_or_else(hash::CpuMode::stock);
    (cover_unpinned(plans, fallback, lanes_widths), records)
}

/// True when the mode matches the shared walk. A failure logs the mode line.
fn kernel_ok(mode: hash::CpuMode, cluster: &affinity::CoreCluster) -> bool {
    if hash::kernel_ready(mode) {
        true
    } else {
        log_mode_check_failed(mode, cluster.sample.id, cluster.part);
        false
    }
}

/// Every mode whose self-check passed.
/// `skip` is a core kernel that already failed and must not be timed.
fn probe_kinds(skip: Option<hash::CpuMode>, cluster: &affinity::CoreCluster) -> Vec<hash::CpuMode> {
    hash::all_modes()
        .into_iter()
        .filter(|mode| Some(*mode) != skip && kernel_ok(*mode, cluster))
        .collect()
}

fn measure_unpinned(width: u32) -> (hash::ClusterPick, hash::ClusterPace) {
    let kinds = unpinned_kinds();
    let mut meter = match hash::ClusterMeter::open(width) {
        Ok(meter) => meter,
        Err(_) => return (empty_pick("unpinned"), empty_pace()),
    };
    log::info("hash", "Measuring CPU hash mode...");
    warm_meter(&mut meter, &kinds);
    let mut sums = PaceSum::new();
    add_rounds(&mut sums, &kinds, "unpinned", 1, |kind| meter.time(kind));
    let pace = sums.pace();
    let pick = hash::choose_cluster("unpinned", &pace);
    (pick, pace)
}

fn opencl_batch_ok(count: u32) -> bool {
    (65536..=2_097_152).contains(&count) && count.is_power_of_two()
}

fn parse_opencl_batch(value: &str) -> Result<u32, String> {
    let text = value.trim();
    let count = if text.eq_ignore_ascii_case("64k") {
        65536
    } else if text.eq_ignore_ascii_case("128k") || text.eq_ignore_ascii_case("132k") {
        131072
    } else if text.eq_ignore_ascii_case("256k") {
        262144
    } else if text.eq_ignore_ascii_case("512k") {
        524288
    } else if text.eq_ignore_ascii_case("1m") {
        1_048_576
    } else if text.eq_ignore_ascii_case("2m") {
        2_097_152
    } else {
        text.parse::<u32>().unwrap_or(0)
    };
    if opencl_batch_ok(count) {
        return Ok(count);
    }
    Err(log::fail(
        "config",
        format!("Invalid opencl-batch value={value}; pass a power of two from 65536 to 2097152"),
    ))
}

fn json_opencl_batch(object: &Map<String, Value>) -> Result<Option<u32>, String> {
    match object.get("opencl-batch") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let count = number.as_u64().ok_or_else(|| {
                log::fail(
                    "config",
                    "Config opencl-batch must be a power of two from 65536 to 2097152",
                )
            })?;
            let count = u32::try_from(count).unwrap_or(0);
            if opencl_batch_ok(count) {
                Ok(Some(count))
            } else {
                Err(log::fail(
                    "config",
                    "Config opencl-batch must be a power of two from 65536 to 2097152",
                ))
            }
        }
        Some(Value::String(text)) => Ok(Some(parse_opencl_batch(text)?)),
        Some(_) => Err(log::fail(
            "config",
            "Config opencl-batch must be a power of two from 65536 to 2097152",
        )),
    }
}

fn parse_opencl_mode(value: &str) -> Result<OpenClMode, String> {
    if value.eq_ignore_ascii_case("single") {
        Ok(OpenClMode::Single)
    } else if value.eq_ignore_ascii_case("lanes") {
        Ok(OpenClMode::Lanes)
    } else if value.eq_ignore_ascii_case("sparse") {
        Ok(OpenClMode::Sparse)
    } else {
        Err(log::fail(
            "config",
            format!("Invalid opencl-mode value={value}; pass {OPENCL_MODE_VALUES}"),
        ))
    }
}

fn json_opencl_mode(object: &Map<String, Value>) -> Result<Option<OpenClMode>, String> {
    match json_text(object, "opencl-mode")? {
        Some(text) => Ok(Some(parse_opencl_mode(&text)?)),
        None => Ok(None),
    }
}

fn unpinned_kinds() -> Vec<hash::CpuMode> {
    let mut kinds = Vec::new();
    for mode in hash::all_modes() {
        if hash::kernel_ready(mode) {
            kinds.push(mode);
        } else {
            log_mode_check_failed(mode, 0, 0);
        }
    }
    kinds
}

fn parse_mode(value: &str) -> Result<HashMode, String> {
    if value.eq_ignore_ascii_case("portable") {
        return Ok(HashMode::Portable);
    }
    if value.eq_ignore_ascii_case("lanes") && hash::CpuMode::from_name("lanes").is_none() {
        return Err(log::fail("config", "Lanes is not in this build"));
    }
    if value.eq_ignore_ascii_case("single") && hash::CpuMode::from_name("single").is_none() {
        return Ok(HashMode::SingleFallback);
    }
    match hash::CpuMode::from_name(value) {
        Some(mode) => Ok(HashMode::Cpu(mode)),
        None => Err(log::fail(
            "config",
            format!("Invalid mode value={value}; pass {}", hash::mode_choices()),
        )),
    }
}

fn parse_proxy_cfg(text: &str) -> Result<crate::socks::Proxy, String> {
    crate::socks::parse_proxy(text).map_err(|err| log::fail("config", err))
}

fn json_proxy(object: &Map<String, Value>) -> Result<Option<crate::socks::Proxy>, String> {
    match json_text(object, "proxy")? {
        Some(text) => Ok(Some(parse_proxy_cfg(&text)?)),
        None => Ok(None),
    }
}

fn single_pool(
    object: &Map<String, Value>,
    user: &str,
    pass: &str,
    name: &str,
    disabled: bool,
    trust_pool: bool,
    proxy: Option<crate::socks::Proxy>,
) -> Result<Vec<PoolSpec>, String> {
    let Some(url) = object.get("url").and_then(Value::as_str) else {
        return Ok(Vec::new());
    };
    if url.is_empty() {
        return Err(log::fail("config", "Config url is empty"));
    }
    let miner = if user.is_empty() {
        FOUNDATION_WALLET
    } else {
        user
    };
    let endpoint = crate::stratum::parse_pool_url(url, miner, pass, false)?;
    Ok(vec![PoolSpec {
        endpoint,
        name: name.to_string(),
        disabled,
        time_limit_secs: None,
        shares_limit: None,
        trust_pool,
        proxy,
    }])
}

fn pool_from_object(
    item: &Map<String, Value>,
    fallback_user: &str,
    fallback_pass: &str,
    index: usize,
    global_trust: bool,
    global_proxy: &Option<crate::socks::Proxy>,
) -> Result<PoolSpec, String> {
    let url = item
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| log::fail("config", format!("Config pool {index} is missing a url")))?;
    if url.is_empty() {
        return Err(log::fail(
            "config",
            format!("Config pool {index} url is empty"),
        ));
    }
    let (user, pass) = credentials(
        item,
        fallback_user,
        fallback_pass,
        &format!("Config pool {index}"),
    )?;
    let user = if user.is_empty() {
        FOUNDATION_WALLET.to_string()
    } else {
        user
    };
    let name = match item.get("name") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => {
            return Err(log::fail(
                "config",
                format!("Config pool {index} name must be a string"),
            ))
        }
    };
    let disabled = match item.get("disabled") {
        None | Some(Value::Null) => false,
        Some(value) => flag_on(value, &format!("Config pool {index} disabled"))?,
    };
    let time_limit = optional_count(item.get("time-limit"), "time-limit")?;
    let shares_limit = optional_count(item.get("shares-limit"), "shares-limit")?;
    let trust_pool = match json_flag(
        item,
        "trust-pool",
        &format!("Config pool {index} trust-pool"),
    )? {
        Some(value) => value,
        None => global_trust,
    };
    let proxy = match json_text(item, "proxy")? {
        Some(text) => Some(parse_proxy_cfg(&text)?),
        None => global_proxy.clone(),
    };
    let endpoint = crate::stratum::parse_pool_url(url, &user, &pass, false)
        .map_err(|err| log::fail("config", format!("Config pool {index} url: {err}")))?;
    Ok(PoolSpec {
        endpoint,
        name,
        disabled,
        time_limit_secs: time_limit,
        shares_limit,
        trust_pool,
        proxy,
    })
}

fn credentials(
    item: &Map<String, Value>,
    fallback_user: &str,
    fallback_pass: &str,
    label: &str,
) -> Result<(String, String), String> {
    let mut user = match item.get("user") {
        None | Some(Value::Null) => fallback_user.to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => {
            return Err(log::fail(
                "config",
                format!("{label} user must be a string"),
            ))
        }
    };
    let mut pass = match item.get("pass") {
        None | Some(Value::Null) => fallback_pass.to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => {
            return Err(log::fail(
                "config",
                format!("{label} pass must be a string"),
            ))
        }
    };
    if let Some(value) = item.get("userpass") {
        if !value.is_null() {
            let text = value
                .as_str()
                .ok_or_else(|| log::fail("config", format!("{label} userpass must be a string")))?;
            let (next_user, next_pass) = split_userpass(text, &format!("{label} userpass"))?;
            user = next_user;
            pass = next_pass;
        }
    }
    Ok((user, pass))
}

fn json_text(object: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.is_empty() => Ok(Some(value.clone())),
        Some(_) => Err(log::fail(
            "config",
            format!("Config {key} must be a non-empty string"),
        )),
    }
}

fn json_flag(object: &Map<String, Value>, key: &str, label: &str) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(flag_on(value, label)?)),
    }
}

fn json_switch(object: &Map<String, Value>, key: &str) -> Result<bool, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(value) => flag_on(value, &format!("Config {key}")),
    }
}

fn flag_on(value: &Value, label: &str) -> Result<bool, String> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Number(number) => {
            if let Some(parsed) = number.as_i64() {
                return Ok(parsed != 0);
            }
            if let Some(parsed) = number.as_u64() {
                return Ok(parsed != 0);
            }
            Err(log::fail(
                "config",
                format!("{label} must be true or false"),
            ))
        }
        Value::String(text) => {
            if text.eq_ignore_ascii_case("true") {
                Ok(true)
            } else if text.eq_ignore_ascii_case("false") {
                Ok(false)
            } else if let Ok(parsed) = text.parse::<i64>() {
                Ok(parsed != 0)
            } else {
                Err(log::fail(
                    "config",
                    format!("{label} must be true or false"),
                ))
            }
        }
        _ => Err(log::fail(
            "config",
            format!("{label} must be true or false"),
        )),
    }
}

fn json_bind(object: &Map<String, Value>) -> Result<Option<Option<control::Bind>>, String> {
    let Some(value) = object.get("api-bind") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return Err(log::fail("config", "Config api-bind must be a string")),
    };
    Ok(Some(control::parse_bind(&text)?))
}

fn json_devices(object: &Map<String, Value>) -> Result<Option<Vec<u32>>, String> {
    let Some(value) = object.get("devices") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => {
            return Err(log::fail(
                "config",
                "Config devices must be indexes such as 0,2",
            ))
        }
    };
    Ok(Some(parse_gpu_list(&text)?))
}

/// CPU workers. `"cpu"` and `"threads"` are the same setting as `--cpu`.
/// `"cpu"` wins when both are present. Neither key selects a GPU.
fn json_cpu_count(object: &Map<String, Value>) -> Result<Option<usize>, String> {
    for key in ["cpu", "threads"] {
        let Some(value) = object.get(key) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        return Ok(Some(json_usize(value, key)?));
    }
    Ok(None)
}

fn optional_count(value: Option<&Value>, name: &str) -> Result<Option<u64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let count = json_u64(value, name)?;
            if count == 0 {
                Ok(None)
            } else {
                Ok(Some(count))
            }
        }
    }
}

fn json_usize(value: &Value, name: &str) -> Result<usize, String> {
    let number = json_u64(value, name)?;
    usize::try_from(number)
        .map_err(|_| log::fail("config", format!("Config {name} is out of range")))
}

fn json_u64(value: &Value, name: &str) -> Result<u64, String> {
    match value {
        Value::Number(number) => number.as_u64().or_else(|| {
            number.as_f64().and_then(|value| {
                if value >= 0.0 && value.fract() == 0.0 && value <= u64::MAX as f64 {
                    Some(value as u64)
                } else {
                    None
                }
            })
        }),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
    .ok_or_else(|| log::fail("config", format!("Config {name} must be a whole number")))
}

fn json_i64(value: &Value, name: &str) -> Result<i64, String> {
    let parsed = match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().and_then(|n| i64::try_from(n).ok()))
            .or_else(|| {
                number.as_f64().and_then(|value| {
                    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64
                    {
                        Some(value as i64)
                    } else {
                        None
                    }
                })
            }),
        Value::String(text) => text.parse().ok(),
        _ => None,
    };
    parsed.ok_or_else(|| log::fail("config", format!("Config {name} must be a whole number")))
}

/// A GPU list is digits with commas and dashes, such as `0`, `0,2`, or `0,2-4`.
fn is_gpu_list(text: &str) -> bool {
    let mut digit = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            digit = true;
        } else if ch != ',' && ch != '-' {
            return false;
        }
    }
    digit
}

/// Exclusive end of a device index. The OpenCL list holds 16 devices,
/// indexes 0 to 15. Opening one takes a slot, and at most 8 slots are open.
const MAX_GPU_INDEX: u32 = 16;

/// Expand a 0-based list. `0,2-4` is devices 0, 2, 3, and 4, in that order.
fn parse_gpu_list(text: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in text.split(',') {
        if part.is_empty() {
            return Err(log::fail(
                "config",
                format!(
                    "GPU list value={text} has an empty entry; use indexes such as 0,2 or 0,1,3"
                ),
            ));
        }
        let index = if let Some((left, right)) = part.split_once('-') {
            let start = parse_gpu_index(left, text)?;
            let end = parse_gpu_index(right, text)?;
            if end < start {
                return Err(log::fail(
                    "config",
                    format!("GPU range {start}-{end} is reversed; put the lower index first"),
                ));
            }
            for value in start..=end {
                push_gpu_index(&mut out, value);
            }
            continue;
        } else {
            parse_gpu_index(part, text)?
        };
        push_gpu_index(&mut out, index);
    }
    if out.is_empty() {
        return Err(log::fail(
            "config",
            format!("GPU list value={text} names no device"),
        ));
    }
    Ok(out)
}

fn parse_gpu_index(text: &str, list: &str) -> Result<u32, String> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(log::fail(
            "config",
            format!("GPU list value={list} bad_entry={text}"),
        ));
    }
    let value: u32 = text
        .parse()
        .map_err(|_| log::fail("config", format!("GPU list value={list} bad_entry={text}")))?;
    if value >= MAX_GPU_INDEX {
        return Err(log::fail(
            "config",
            format!(
                "GPU index {value} is outside 0 to {}; use an index from 0 to {}",
                MAX_GPU_INDEX - 1,
                MAX_GPU_INDEX - 1
            ),
        ));
    }
    Ok(value)
}

fn push_gpu_index(out: &mut Vec<u32>, value: u32) {
    if !out.contains(&value) {
        out.push(value);
    }
}

/// Meter name for one opened GPU. A lone first device keeps the name `gpu`.
fn gpu_meter_name(index: u32, opened: usize) -> String {
    if opened == 1 && index == 0 {
        "gpu".to_string()
    } else {
        format!("gpu{index:02}")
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

fn take_lanes_width(
    args: &[String],
    index: &mut usize,
    inline: Option<String>,
) -> Result<u32, String> {
    let value = if let Some(value) = inline {
        *index += 1;
        value
    } else {
        *index += 1;
        match args.get(*index) {
            Some(value) => {
                let value = value.clone();
                *index += 1;
                value
            }
            None => String::new(),
        }
    };
    parse_lanes_width(&value)
}

fn parse_cpu_priority(value: &str) -> Result<u8, String> {
    let parsed = value.parse::<u8>().ok().filter(|level| *level <= 5);
    parsed.ok_or_else(|| {
        log::fail(
            "config",
            format!("Invalid cpu-priority value={value}; pass a whole number from 0 to 5"),
        )
    })
}

fn parse_lanes_width(value: &str) -> Result<u32, String> {
    let bad = |shown: &str| {
        log::fail(
            "config",
            format!("Invalid lanes-width value={shown}; pass an integer from 8 to 64"),
        )
    };
    if value.is_empty() {
        return Err(bad("missing"));
    }
    let width = value.parse::<u32>().map_err(|_| bad(value))?;
    if !(8..=64).contains(&width) {
        return Err(bad(value));
    }
    Ok(width)
}

fn next_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, String> {
    *index += 1;
    let value = args
        .get(*index)
        .cloned()
        .ok_or_else(|| log::fail("config", format!("Missing value for flag={flag}")))?;
    *index += 1;
    Ok(value)
}

fn require_opencl() -> Result<(), String> {
    #[cfg(feature = "opencl")]
    {
        Ok(())
    }
    #[cfg(not(feature = "opencl"))]
    {
        Err(log::fail("gpu", "OpenCL is not available in this build"))
    }
}

struct OpenedDevice {
    index: u32,
    name: String,
    pci: String,
    slot: i32,
}

/// Open limit, the same cap as the native slot table.
#[cfg(feature = "opencl")]
const GPU_OPEN_LIMIT: usize = 8;

/// A flag, a config key, or a non-empty VAIM_OPENCL_MODE names one kernel for every GPU.
#[cfg(feature = "opencl")]
fn opencl_mode_locked(mode: Option<&str>) -> bool {
    if mode.is_some() {
        return true;
    }
    std::env::var("VAIM_OPENCL_MODE").is_ok_and(|value| !value.trim().is_empty())
}

#[cfg(feature = "opencl")]
fn opened_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
) -> Result<Vec<OpenedDevice>, String> {
    Ok(
        open_plan(plan, platform, opencl_mode, opencl_bench, opencl_batch)?
            .into_iter()
            .map(|device| OpenedDevice {
                index: device.index,
                name: device.name,
                pci: device.pci,
                slot: device.slot.expect("an opened GPU has a slot"),
            })
            .collect(),
    )
}

#[cfg(feature = "opencl")]
fn wanted_gpu_indexes(plan: &GpuPlan, listed: &[hash::OpenClDevice]) -> Vec<u32> {
    match plan {
        GpuPlan::Off => Vec::new(),
        GpuPlan::All => listed
            .iter()
            .take(GPU_OPEN_LIMIT)
            .map(|device| device.index)
            .collect(),
        GpuPlan::Indexes(list) => {
            let mut out = Vec::new();
            for index in list {
                if out.len() == GPU_OPEN_LIMIT {
                    break;
                }
                if out.contains(index) {
                    continue;
                }
                out.push(*index);
            }
            out
        }
    }
}

#[cfg(feature = "opencl")]
fn saved_gpu<'a>(
    saved: &'a [tune::GpuRecord],
    pci: &str,
    name: &str,
) -> Option<&'a tune::GpuRecord> {
    saved
        .iter()
        .find(|record| tune::same_gpu(record, pci, name))
}

/// Unset mode. Reuse a matching GPU, measure the rest, and write one GPU section.
#[cfg(feature = "opencl")]
fn open_tuned_gpus(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, String> {
    let saved = match tune::load_gpus() {
        tune::GpuLoaded::Ready(records) => records,
        tune::GpuLoaded::Missing => Vec::new(),
        tune::GpuLoaded::Unusable(message) => {
            log::warn("gpu", message);
            Vec::new()
        }
    };
    let listed = hash::list_devices(platform)?;
    let wanted = wanted_gpu_indexes(plan, &listed);
    let listed_wanted: Vec<&hash::OpenClDevice> = wanted
        .iter()
        .filter_map(|index| listed.iter().find(|device| device.index == *index))
        .collect();
    let all_saved = !retune
        && !listed_wanted.is_empty()
        && listed_wanted.iter().all(|device| {
            saved_gpu(&saved, &device.pci, &device.name)
                .is_some_and(|record| tune::gpu_mode_name(record.mode).is_some())
        });
    for index in &wanted {
        let mode = if retune {
            -1
        } else {
            listed
                .iter()
                .find(|device| device.index == *index)
                .and_then(|device| saved_gpu(&saved, &device.pci, &device.name))
                .filter(|record| tune::gpu_mode_name(record.mode).is_some())
                .map(|record| record.mode)
                .unwrap_or(-1)
        };
        hash::set_opencl_device_mode(*index, mode);
    }
    if all_saved {
        log::info("gpu", "GPU tune source=saved");
        for device in &listed_wanted {
            if let Some(record) = saved_gpu(&saved, &device.pci, &device.name) {
                log::info("gpu", &record.line);
            }
        }
    }
    let opened = opened_devices(plan, platform, None, opencl_bench, opencl_batch)?;
    let mut attempted = vec![false; saved.len()];
    for device in &listed_wanted {
        for (index, record) in saved.iter().enumerate() {
            if tune::same_gpu(record, &device.pci, &device.name) {
                attempted[index] = true;
            }
        }
    }
    let mut merged = Vec::new();
    for (index, record) in saved.iter().enumerate() {
        if !attempted[index] {
            upsert_gpu(&mut merged, record.clone());
        }
    }
    let mut measured_lines = Vec::new();
    for device in &opened {
        let Some(result) = hash::gpu_tune_result(device.slot) else {
            continue;
        };
        if result.measured {
            if let Some(record) = tune::gpu_record(
                &device.pci,
                &device.name,
                &result.platform,
                device.index,
                result.mode,
                result.rates,
            ) {
                measured_lines.push(record.line.clone());
                upsert_gpu(&mut merged, record);
            }
        } else if let Some(record) = saved_gpu(&saved, &device.pci, &device.name) {
            upsert_gpu(&mut merged, record.clone());
        }
    }
    let dropped = saved.iter().enumerate().any(|(index, record)| {
        attempted[index]
            && !merged
                .iter()
                .any(|kept| tune::same_gpu(kept, &record.pci, &record.name))
    });
    if !measured_lines.is_empty() || dropped {
        if !measured_lines.is_empty() {
            log::info("gpu", "GPU tune source=measured");
            for line in &measured_lines {
                log::info("gpu", line);
            }
        }
        tune::store_gpus(&merged);
    }
    Ok(opened)
}

#[cfg(feature = "opencl")]
fn upsert_gpu(merged: &mut Vec<tune::GpuRecord>, record: tune::GpuRecord) {
    if let Some(slot) = merged
        .iter_mut()
        .find(|kept| tune::same_gpu(kept, &record.pci, &record.name))
    {
        *slot = record;
    } else {
        merged.push(record);
    }
}

#[cfg(feature = "opencl")]
fn collect_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, String> {
    if matches!(plan, GpuPlan::Off) {
        return Ok(Vec::new());
    }
    if opencl_mode_locked(opencl_mode) {
        return opened_devices(plan, platform, opencl_mode, opencl_bench, opencl_batch);
    }
    open_tuned_gpus(plan, platform, opencl_bench, opencl_batch, retune)
}

#[cfg(not(feature = "opencl"))]
fn collect_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, String> {
    let _ = (
        plan,
        platform,
        opencl_mode,
        opencl_bench,
        opencl_batch,
        retune,
    );
    Ok(Vec::new())
}

/// One `vaim -n` row. The index is printed as stored, counting from 0.
#[cfg(feature = "opencl")]
fn format_listed_device(index: u32, name: &str, pci: &str) -> String {
    if pci.is_empty() {
        format!("{index}\t{name}")
    } else {
        format!("{index}\t{name}\t{pci}")
    }
}

#[cfg(feature = "opencl")]
fn print_devices(platform: Option<&str>) -> Result<(), String> {
    let listed = hash::list_devices(platform)?;
    if listed.is_empty() {
        println!("No OpenCL device");
        return Ok(());
    }
    for device in listed {
        println!(
            "{}",
            format_listed_device(device.index, &device.name, &device.pci)
        );
    }
    Ok(())
}

#[cfg(feature = "opencl")]
fn open_plan(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
) -> Result<Vec<hash::OpenClDevice>, String> {
    match plan {
        GpuPlan::Off => Ok(Vec::new()),
        GpuPlan::All => hash::open_gpus(&[], platform, opencl_mode, opencl_bench, opencl_batch),
        GpuPlan::Indexes(list) => {
            hash::open_gpus(list, platform, opencl_mode, opencl_bench, opencl_batch)
        }
    }
}

fn detach_background(background: &Background) -> Result<(), String> {
    let log_file = match background {
        Background::Off => {
            return Err(log::fail("main", "Background was not requested"));
        }
        Background::Discard => None,
        Background::BesideBinary | Background::Path(_) => {
            let path = background_log_path(background)?;
            Some(open_background_log(&path)?)
        }
    };
    let exe = std::env::current_exe()
        .map_err(|err| log::fail("main", format!("Cannot find this program to detach: {err}")))?;
    let mut cmd = std::process::Command::new(exe);
    let raw: Vec<String> = std::env::args().skip(1).collect();
    for arg in background_child_args(&raw) {
        cmd.arg(arg);
    }
    cmd.env(DETACHED_ENV, "1")
        .stdin(std::process::Stdio::null());
    match log_file {
        None => {
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
        }
        Some(file) => {
            let stderr = file.try_clone().map_err(|err| {
                log::fail("main", format!("Cannot dup the background log: {err}"))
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
    cmd.spawn()
        .map_err(|err| log::fail("main", format!("Cannot start in the background: {err}")))?;
    std::process::exit(0);
}

struct SessionOpts {
    verbose: bool,
    ping: Option<bool>,
    clean_on_prevhash: bool,
    submit_stale: bool,
    subscribe_extranonce: bool,
    time_limit: Option<u64>,
    shares_limit: Option<u64>,
    started: Instant,
}

fn missing_gpu_message(detail: &str) -> String {
    if detail.is_empty() {
        "GPU was requested but no device is open".to_string()
    } else {
        format!("GPU was requested but no device is open: {detail}")
    }
}

#[cfg(feature = "opencl")]
fn missing_gpu_detail() -> String {
    missing_gpu_message(&hash::gpu_check_message())
}

#[cfg(not(feature = "opencl"))]
fn missing_gpu_detail() -> String {
    missing_gpu_message("")
}

fn run_miner(config: Config) -> Result<(), String> {
    if config.lanes_width.is_some() && !hash::lanes_can_run() {
        return Err(log::fail("config", "Lanes is not available on this CPU"));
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
        return Err(log::fail("gpu", missing_gpu_detail()));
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
        std::thread::available_parallelism()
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

    let connector = pool_tls_config()
        .map_err(|err| log::fail("net", format!("Cannot build the TLS connector: {err}")))?;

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
    let control_handle = config.control.map(|bind| {
        let shared = Arc::clone(&shared);
        thread::spawn(move || control::serve(shared, bind.addr, bind.port, control_allow))
    });

    let (tx, rx) = mpsc::sync_channel::<ShareMsg>(64);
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
        let shared = Arc::clone(&shared);
        let tx = tx.clone();
        let pinned = pin_to.get(index).copied();
        let plan = plans.get(index).copied().unwrap_or_else(CpuPlan::stock);
        let mode = plan.mode;
        let mut lanes_width = plan.lanes_width;
        workers.push(
            thread::Builder::new()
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
                        shared,
                        tx,
                    )
                })
                .map_err(|err| {
                    log::fail("worker", format!("Cannot start a worker thread: {err}"))
                })?,
        );
    }
    for (offset, device) in devices.iter().enumerate() {
        let shared = Arc::clone(&shared);
        let tx = tx.clone();
        let seat = GpuSeat {
            slot: device.slot,
            name: gpu_names[offset].clone(),
        };
        let index = config.threads + offset;
        let thread_name = seat.name.clone();
        let allow_cpu = config.threads > 0;
        workers.push(
            thread::Builder::new()
                .name(thread_name)
                .spawn(move || {
                    worker(
                        index,
                        worker_count,
                        gpu_count,
                        Some(seat),
                        allow_cpu,
                        gpu_mode,
                        portable,
                        0,
                        shared,
                        tx,
                    )
                })
                .map_err(|err| log::fail("worker", format!("Cannot start a GPU worker: {err}")))?,
        );
    }
    drop(tx);

    let quiet = config.quiet;
    let status = {
        let shared = Arc::clone(&shared);
        thread::spawn(move || status_loop(shared, quiet))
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

    let session_err = session_loop(shared.clone(), rx, connector, &opts);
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

fn stopping(shared: &Shared) -> bool {
    if crate::interrupt::requested() {
        shared.shutdown.store(true, Ordering::Relaxed);
    }
    shared.shutdown.load(Ordering::Relaxed)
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

/// Removes the worker's stop handle before the hasher is dropped.
struct StopRegistration {
    shared: Arc<Shared>,
    flag: StopFlag,
}

impl StopRegistration {
    fn watch(shared: &Arc<Shared>, hasher: &Hasher) -> Self {
        let flag = StopFlag::from_hasher(hasher);
        shared.register_stop(flag);
        Self {
            shared: Arc::clone(shared),
            flag,
        }
    }

    fn set(&self, stop: bool) {
        self.flag.set(stop);
    }
}

impl Drop for StopRegistration {
    fn drop(&mut self) {
        self.shared.unregister_stop(self.flag);
    }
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
    let stop = StopRegistration::watch(&shared, &hasher);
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
                let (_, message) = log::split_error(&err);
                log::warn("job", &format!("Rejected job: {message}"));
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
                let fields = job::share_fields(job, nonce, &pool_solution);
                if let Some(hash) = hash {
                    // Blocking here would ignore pause and stall the hash round.
                    enqueue_share(
                        &submits,
                        &shared,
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
                    );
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
                        match hash::mine_round_gpu(
                            slot,
                            &mut hasher,
                            job,
                            cpu,
                            workers,
                            gpus,
                            &mut cursor,
                            step,
                            generation,
                            &|| shared.generation(),
                            &target,
                            &mut submit,
                        ) {
                            Ok(batch) => Ok(batch),
                            Err(err) => {
                                if leave_gpu(&worker_name, &err, allow_cpu, &mut gpu_told) {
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
            enqueue_share(
                &submits,
                &shared,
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
            );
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

fn worker_field(snap: &crate::state::Snapshot, worker: Option<usize>) -> String {
    let Some(index) = worker else {
        return String::new();
    };
    match snap.solvers.get(index) {
        Some((name, _)) => format!(" worker={name}"),
        None => String::new(),
    }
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

fn endpoint_fields(endpoint: &PoolEndpoint) -> String {
    format!(
        "host={} port={} ssl={}",
        endpoint.host,
        endpoint.port,
        if endpoint.ssl { "yes" } else { "no" }
    )
}

fn session_loop(
    shared: Arc<Shared>,
    rx: Receiver<ShareMsg>,
    connector: Arc<ClientConfig>,
    opts: &SessionOpts,
) -> Result<(), String> {
    let mut fails = 0u32;
    let mut fail_pool = usize::MAX;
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
        let io = match dial(&endpoint, &connector, plan.connect, &shared) {
            Ok(io) => {
                fails = 0;
                io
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
        let connected = run_connected(io, &shared, &rx, &endpoint, opts);
        shared.mark_disconnected();
        shared.clear_work();
        while rx.try_recv().is_ok() {}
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
    while rx.try_recv().is_ok() {}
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

/// First time this generation sends `solution`, keep it. A repeat is the same
/// proof the pool already has for this job.
fn claim_submit(
    seen: &mut HashSet<String>,
    seen_generation: &mut u64,
    generation: u64,
    solution: &str,
) -> bool {
    if *seen_generation != generation {
        seen.clear();
        *seen_generation = generation;
    }
    seen.insert(solution.to_string())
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
    let exhausted = plan.give_up_after.is_some_and(|limit| *fails > limit);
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

fn enqueue_share(submits: &SyncSender<ShareMsg>, shared: &Shared, message: ShareMsg) {
    let reason = match submits.try_send(message) {
        Ok(()) => return,
        Err(TrySendError::Full(_)) => "queue full",
        Err(TrySendError::Disconnected(_)) => "session closed",
    };
    let count = shared.note_dropped_share();
    log::warn(
        "pool",
        &format!("Dropped share reason={reason} count={count}"),
    );
}

fn run_connected(
    mut io: Io,
    shared: &Shared,
    rx: &Receiver<ShareMsg>,
    endpoint: &PoolEndpoint,
    opts: &SessionOpts,
) -> Result<(), String> {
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
    let mut sent_solutions = HashSet::new();
    let mut sent_generation = 0u64;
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
                        log::debug("pool", &format!("Recv line={}", log::pool_field(line)));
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
            ReadEvent::Eof => return Err("The pool closed the connection".into()),
        }

        // A full drain would stop reading pool replies, and the 5-second
        // submit timeout would drop a live connection. A short batch still
        // clears a quiet pool faster than one share per read timeout.
        if stopping(shared) || shared.disconnect.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut sent = 0usize;
        while sent < SHARE_BATCH {
            let message = match rx.try_recv() {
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
                &mut sent_generation,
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
) -> Result<bool, String> {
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
                note_reconnect(shared, endpoint, parsed);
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
) -> Result<(), String> {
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

fn note_reconnect(shared: &Shared, endpoint: &PoolEndpoint, parsed: Result<Reconnect, String>) {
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
fn refuse_or_warn(shared: &Shared, err: String) -> Result<(), String> {
    if job::is_incompatible_pool(&err) {
        let (_, message) = log::split_error(&err);
        if shared.retire_active() {
            log::warn("job", message);
            log::warn("net", "Switching pool");
            Ok(())
        } else {
            shared.request_shutdown();
            Err(err)
        }
    } else {
        let (_, message) = log::split_error(&err);
        log::warn("job", &format!("Ignored job: {message}"));
        Ok(())
    }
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

fn send_effect(io: &mut Io, effect: Effect, verbose: bool) -> Result<(), String> {
    if let Effect::Send(line) = effect {
        write_line(io, &line, verbose)?;
    }
    Ok(())
}

const STRATUM_LINE_CAP: &str =
    "Stratum line reached 65536 bytes; disconnecting so the pool can be tried again";

fn write_line(io: &mut Io, line: &str, verbose: bool) -> Result<(), String> {
    if verbose {
        log::debug("pool", &send_log_text(line));
    }
    io.write_all(line.as_bytes())
        .map_err(|err| err.to_string())?;
    io.write_all(b"\n").map_err(|err| err.to_string())?;
    io.flush().map_err(|err| err.to_string())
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

fn read_chunk(io: &mut Io, chunk: &mut [u8]) -> Result<ReadEvent, String> {
    match io.read(chunk) {
        Ok(0) => Ok(ReadEvent::Eof),
        Ok(size) => Ok(ReadEvent::Data(size)),
        Err(err)
            if err.kind() == std::io::ErrorKind::WouldBlock
                || err.kind() == std::io::ErrorKind::TimedOut =>
        {
            Ok(ReadEvent::Timeout)
        }
        Err(err) => Err(err.to_string()),
    }
}

fn set_keepalive(tcp: &TcpStream) -> Result<(), String> {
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
                std::mem::size_of_val(&on) as libc::socklen_t,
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
                std::mem::size_of_val(&on) as libc::c_int,
            )
        }
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

fn dial(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    shared: &Shared,
) -> Result<Io, String> {
    if let Some(proxy) = shared.active_proxy() {
        return dial_proxy(endpoint, connector, timeout, &proxy, shared);
    }
    dial_direct(endpoint, connector, timeout, shared)
}

fn dial_resolved(
    host: &str,
    port: u16,
    shared: &Shared,
    mut connect: impl FnMut(&SocketAddr) -> Result<Io, String>,
) -> Result<Io, String> {
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|err| err.to_string())?;
    let mut last = format!("no address for {host}");
    let mut tried = false;
    for addr in addrs {
        tried = true;
        match connect(&addr) {
            Ok(io) => return Ok(io),
            Err(err) => last = err,
        }
        if stopping(shared) {
            return Err(last);
        }
    }
    if !tried {
        return Err(format!("no address for {host}"));
    }
    Err(last)
}

fn dial_direct(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    timeout: Duration,
    shared: &Shared,
) -> Result<Io, String> {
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
) -> Result<Io, String> {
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
) -> Result<Io, String> {
    let tcp = TcpStream::connect_timeout(addr, timeout).map_err(|err| err.to_string())?;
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
) -> Result<Io, String> {
    let mut tcp = TcpStream::connect_timeout(addr, timeout).map_err(|err| err.to_string())?;
    prepare_tcp(&tcp, timeout)?;
    crate::socks::handshake(&mut tcp, proxy, &endpoint.host, endpoint.port, || {
        stopping(shared)
    })?;
    into_io(endpoint, connector, tcp, shared)
}

fn prepare_tcp(tcp: &TcpStream, timeout: Duration) -> Result<(), String> {
    tcp.set_nodelay(true).map_err(|err| err.to_string())?;
    set_keepalive(tcp)?;
    // Bound the handshake by the connect timeout, and let a later write fail
    // instead of blocking the session thread.
    tcp.set_read_timeout(Some(timeout))
        .map_err(|err| err.to_string())?;
    tcp.set_write_timeout(Some(timeout))
        .map_err(|err| err.to_string())?;
    Ok(())
}

fn into_io(
    endpoint: &PoolEndpoint,
    connector: &Arc<ClientConfig>,
    tcp: TcpStream,
    shared: &Shared,
) -> Result<Io, String> {
    if endpoint.ssl {
        let mut tls = tls_handshake(Arc::clone(connector), &endpoint.host, tcp, || {
            stopping(shared)
        })?;
        tls.get_mut()
            .set_read_timeout(Some(Duration::from_millis(500)))
            .map_err(|err| err.to_string())?;
        Ok(Io::Tls(Box::new(tls)))
    } else {
        tcp.set_read_timeout(Some(Duration::from_millis(500)))
            .map_err(|err| err.to_string())?;
        Ok(Io::Tcp(tcp))
    }
}

enum Io {
    Tcp(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for Io {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Io::Tcp(stream) => stream.read(buf),
            Io::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for Io {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Io::Tcp(stream) => stream.write(buf),
            Io::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Io::Tcp(stream) => stream.flush(),
            Io::Tls(stream) => stream.flush(),
        }
    }
}
