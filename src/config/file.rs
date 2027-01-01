// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! JSON config file and the values shared with the command line.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Map, Value};

use super::fetch::fetch_config;
use crate::affinity;
use crate::control;
use crate::error::Error;
use crate::hash;
use crate::state::{GiveUp, PoolSpec};

pub(crate) struct Config {
    pub(crate) pools: Vec<PoolSpec>,
    /// CPU workers. Every allowed core when no device is selected and no CPU
    /// count is set. Zero when devices are selected and no CPU count is set.
    /// An explicit zero also turns the CPU off. The maximum is twice the
    /// allowed core count. `--cpu` and `-t` set this. Neither flag selects a device.
    pub(crate) threads: usize,
    /// OpenCL devices to open. Off when no device is selected.
    pub(crate) gpus: GpuPlan,
    /// Command socket. None leaves it off. Off unless `-b` or the config sets it.
    pub(crate) control: Option<control::Bind>,
    pub(crate) control_allow: Vec<control::WriteAllow>,
    pub(crate) verbose: bool,
    pub(crate) quiet: bool,
    pub(crate) ping: Option<bool>,
    /// A notify is clean only when the previous block hash changes.
    /// A job that is not clean leaves the current work alone.
    pub(crate) clean_on_prevhash: bool,
    pub(crate) submit_stale: bool,
    pub(crate) subscribe_extranonce: bool,
    pub(crate) give_up: GiveUp,
    /// Set by `-T` or the file. Absent uses 300s, or 60s with several pools.
    pub(crate) timeout: Option<Duration>,
    /// Set by `-R` or the file. Absent uses 30s, or 5s with several pools.
    pub(crate) pause: Option<Duration>,
    /// CPU hasher. Lanes and stock both run several nonces at once on the AES path.
    pub(crate) mode: HashMode,
    /// False when neither the command line nor the config file set `--mode`.
    pub(crate) mode_set: bool,
    /// `--retune`. Measure again. A set mode is not written back.
    pub(crate) retune: bool,
    /// `--lanes-width`. `Some` replaces the L2 width for every CPU worker.
    /// A measurement made with this set is not written to `vaim-tune.txt`.
    pub(crate) lanes_width: Option<u32>,
    /// Seconds from startup before the process exits.
    pub(crate) time_limit: Option<u64>,
    /// Accepted plus rejected shares before the process exits.
    pub(crate) shares_limit: Option<u64>,
    pub(crate) background: Background,
    /// No `-u`, URL wallet, or config user. The pools use the foundation address.
    pub(crate) default_wallet: bool,
    /// `--opencl-platform`. None keeps the automatic vendor-over-rusticl choice.
    pub(crate) opencl_platform: Option<String>,
    /// `--opencl-mode`. None keeps `VAIM_OPENCL_MODE`. Both unset tunes each GPU.
    pub(crate) opencl_mode: Option<OpenClMode>,
    /// `--opencl-bench`. With an explicit mode, time each kernel that matched, then mine.
    pub(crate) opencl_bench: bool,
    /// `--opencl-batch`. None keeps `VAIM_OPENCL_BATCH`, which defaults to 131072.
    pub(crate) opencl_batch: Option<u32>,
    /// CPU hashing thread priority, 0 (idle) through 5 (highest). 2 is the OS default.
    pub(crate) cpu_priority: u8,
    /// `--max-cpu-temp`. None leaves the CPU limit off.
    pub(crate) max_cpu_temp: Option<f32>,
    /// `--max-gpu-temp`. None leaves the GPU limit off.
    pub(crate) max_gpu_temp: Option<f32>,
    /// Degrees below the limit before a paused worker resumes.
    pub(crate) temp_margin: f32,
    /// Global `trust-pool`. seturl uses this. `--trust-pool` forces every pool on.
    pub(crate) trust_default: bool,
    /// Global proxy. seturl uses this. `--proxy` replaces every pool's proxy.
    pub(crate) proxy_default: Option<crate::socks::Proxy>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GpuPlan {
    Off,
    /// `--gpu` with no list. Every device, up to the open limit.
    All,
    /// Explicit 0-based indexes from `--gpu` or `-d`.
    Indexes(Vec<u32>),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Background {
    Off,
    Discard,
    BesideBinary,
    Path(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HashMode {
    Portable,
    Cpu(hash::CpuMode),
    /// `--mode single` on a build without the AES walk. It logs single and runs stock.
    SingleFallback,
}

impl HashMode {
    pub(in crate::config) fn stock() -> Self {
        Self::Cpu(hash::CpuMode::stock())
    }

    pub(in crate::config) fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::SingleFallback => "single",
            Self::Cpu(mode) => mode.name(),
        }
    }

    pub(crate) fn is_portable(self) -> bool {
        matches!(self, Self::Portable)
    }

    pub(crate) fn is_lanes(self) -> bool {
        matches!(self, Self::Cpu(mode) if mode.is_lanes())
    }

    pub(in crate::config) fn ignores_lanes_width(self) -> bool {
        match self {
            Self::SingleFallback => true,
            Self::Cpu(mode) => mode.is_single(),
            Self::Portable => false,
        }
    }
}

/// The command line value wins when its flag was present.
pub(in crate::config) fn pick<T>(set: bool, cli: T, file: T) -> T {
    if set {
        cli
    } else {
        file
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpenClMode {
    Single,
    Lanes,
    Sparse,
}

impl OpenClMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Lanes => "lanes",
            Self::Sparse => "sparse",
        }
    }
}

const OPENCL_MODE_VALUES: &str = "single, lanes, or sparse";

pub(in crate::config) struct FileDefaults {
    pub(in crate::config) pools: Vec<PoolSpec>,
    pub(in crate::config) devices: Option<Vec<u32>>,
    pub(in crate::config) cpu: Option<usize>,
    pub(in crate::config) api_bind: Option<Option<control::Bind>>,
    pub(in crate::config) api_allow: Vec<control::WriteAllow>,
    /// A config user, userpass, or wallet inside a pool URL.
    pub(in crate::config) wallet_specified: bool,
    pub(in crate::config) debug: bool,
    pub(in crate::config) quiet: bool,
    pub(in crate::config) retries: Option<GiveUp>,
    pub(in crate::config) retry_pause: Option<u64>,
    pub(in crate::config) timeout: Option<u64>,
    pub(in crate::config) time_limit: Option<u64>,
    pub(in crate::config) shares_limit: Option<u64>,
    pub(in crate::config) mode: HashMode,
    pub(in crate::config) mode_set: bool,
    pub(in crate::config) submit_stale: bool,
    pub(in crate::config) no_extranonce: bool,
    pub(in crate::config) no_stratum: bool,
    pub(in crate::config) clean_on_prevhash: bool,
    pub(in crate::config) ping: bool,
    pub(in crate::config) keepalive: bool,
    pub(in crate::config) background: bool,
    pub(in crate::config) opencl_platform: Option<String>,
    pub(in crate::config) opencl_mode: Option<OpenClMode>,
    pub(in crate::config) opencl_bench: bool,
    pub(in crate::config) opencl_batch: Option<u32>,
    pub(in crate::config) cpu_priority: Option<u8>,
    pub(in crate::config) trust_pool: bool,
    pub(in crate::config) proxy: Option<crate::socks::Proxy>,
    pub(in crate::config) max_cpu_temp: Option<f32>,
    pub(in crate::config) max_gpu_temp: Option<f32>,
    /// None keeps the 10 degree default.
    pub(in crate::config) temp_margin: Option<f32>,
    /// Security keys present in a URL config and not applied.
    pub(in crate::config) ignored: Vec<String>,
}

impl FileDefaults {
    pub(in crate::config) fn empty() -> Self {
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
            ignored: Vec::new(),
        }
    }
}

/// Security fields a config applied. `ignored` lists keys a URL config did not apply.
pub struct LoadedConfig {
    pub trust_pool: bool,
    pub background: bool,
    pub api_bind: bool,
    pub api_allow: usize,
    pub proxy: bool,
    pub pool_trust: Vec<bool>,
    pub pool_proxy: Vec<bool>,
    pub ignored: Vec<String>,
}

/// Parse one JSON config. `from_url` drops the keys a remote file must not set.
pub fn load_config_json(text: &str, from_url: bool) -> Result<LoadedConfig, crate::error::Error> {
    let defaults = load_config_text(text, from_url)?;
    Ok(LoadedConfig {
        trust_pool: defaults.trust_pool,
        background: defaults.background,
        api_bind: defaults.api_bind.is_some(),
        api_allow: defaults.api_allow.len(),
        proxy: defaults.proxy.is_some(),
        pool_trust: defaults.pools.iter().map(|pool| pool.trust_pool).collect(),
        pool_proxy: defaults
            .pools
            .iter()
            .map(|pool| pool.proxy.is_some())
            .collect(),
        ignored: defaults.ignored,
    })
}

/// A margin at or above an enabled limit keeps a paused worker paused.
pub(in crate::config) fn check_resume_margin(
    cpu: Option<f32>,
    gpu: Option<f32>,
    margin: f32,
) -> Result<(), Error> {
    for (name, limit) in [("max-cpu-temp", cpu), ("max-gpu-temp", gpu)] {
        if let Some(limit) = limit.filter(|limit| margin >= *limit) {
            return Err(Error::config(format!(
                "temp-resume-margin {margin:.0} must be below {name} {limit:.0}"
            )));
        }
    }
    Ok(())
}

pub(in crate::config) const FOUNDATION_WALLET: &str = "REpxm9bCLMiHRNVPA9unPBWixie7uHFA5C";

pub(in crate::config) fn default_cpu_count() -> usize {
    let ranked = affinity::ranked_cores().len();
    if ranked > 0 {
        return ranked;
    }
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}

pub(in crate::config) fn default_pools(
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

pub(in crate::config) fn url_wallet(url: &str) -> Option<&str> {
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

pub(in crate::config) fn url_has_wallet(url: &str) -> bool {
    url_wallet(url).is_some()
}

pub(crate) fn foundation_warning(wallet: &str) -> String {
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

pub(in crate::config) fn ensure_verus(name: &str, where_: &str) -> Result<(), Error> {
    if name.eq_ignore_ascii_case("verus") {
        Ok(())
    } else {
        Err(Error::config(format!("{where_} algo {name} is not verus")))
    }
}

pub(in crate::config) fn split_userpass(
    value: &str,
    label: &str,
) -> Result<(String, String), Error> {
    match value.split_once(':') {
        Some((user, pass)) if !user.is_empty() => Ok((user.to_string(), pass.to_string())),
        _ => Err(Error::config(format!(
            "{label} needs a wallet and a colon, as in wallet:password"
        ))),
    }
}

pub(in crate::config) fn parse_retries(value: &str) -> Result<GiveUp, Error> {
    let parsed: i64 = value.parse().map_err(|_| {
        Error::config(format!(
            "Invalid retries value={value}; pass -1 or a number from 0 up"
        ))
    })?;
    give_up_from_i64(parsed, "retries")
}

fn give_up_from_i64(value: i64, name: &str) -> Result<GiveUp, Error> {
    if value == -1 {
        Ok(GiveUp::Forever)
    } else if value >= 0 && value <= i64::from(u32::MAX) {
        Ok(GiveUp::After(value as u32))
    } else {
        Err(Error::config(format!(
            "Invalid {name} value={value}; pass -1 or a number from 0 up"
        )))
    }
}

pub(in crate::config) fn parse_seconds(value: &str, flag: &str) -> Result<u64, Error> {
    value.parse().map_err(|_| {
        Error::config(format!(
            "Invalid {flag} value={value}; pass a whole number of seconds"
        ))
    })
}

pub(in crate::config) fn load_file(
    path: Option<&str>,
    urls_empty: bool,
) -> Result<FileDefaults, Error> {
    if let Some(path) = path {
        let (text, from_url) = read_config_source(path)?;
        let defaults = load_config_text(&text, from_url)?;
        for key in &defaults.ignored {
            crate::log::warn("config", &format!("Ignored config key {key} from a URL"));
        }
        return Ok(defaults);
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
        Error::io("config", format!("Cannot read {name} beside this program"))
    })?;
    load_config_text(&text, false)
}

/// Prefer `config.json` beside the binary, then the file `ccminer.conf`.
fn default_config_path() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    for name in ["config.json", "ccminer.conf"] {
        let path = dir.join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn read_config_source(source: &str) -> Result<(String, bool), Error> {
    if source.contains("://") {
        if !(source.starts_with("http://") || source.starts_with("https://")) {
            return Err(Error::config(
                "Config URL must start with http:// or https://",
            ));
        }
        if source.starts_with("http://") {
            crate::log::warn("config", "Config URL uses http and is not encrypted");
        }
        let (body, final_url) = fetch_config(source, 0)?;
        crate::log::info("config", &format!("Config URL {final_url}"));
        return Ok((body, true));
    }
    std::fs::read_to_string(source)
        .map(|text| (text, false))
        .map_err(|_| {
            Error::io(
                "config",
                "Cannot read the config file; pass -c with a JSON file",
            )
        })
}

pub(in crate::config) fn parse_threads(value: &str) -> Result<usize, Error> {
    value.parse().map_err(|_| {
        Error::config(format!(
            "Invalid thread count value={value}; pass --cpu or -t with a whole number"
        ))
    })
}

pub(in crate::config) fn check_threads(parsed: usize) -> Result<usize, Error> {
    if parsed == 0 {
        return Ok(0);
    }
    let cores = default_cpu_count();
    let maximum = cores.saturating_mul(2);
    if parsed > maximum {
        return Err(Error::config(format!(
            "CPU workers {parsed} is above the maximum {maximum}; this machine has {cores} cores"
        )));
    }
    Ok(parsed)
}

fn strip_json_strings(value: &mut Value) {
    match value {
        Value::String(text) => *text = crate::log::printable_ascii(text),
        Value::Array(items) => {
            for item in items {
                strip_json_strings(item);
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                strip_json_strings(item);
            }
        }
        _ => {}
    }
}

fn load_config_text(text: &str, from_url: bool) -> Result<FileDefaults, Error> {
    let mut value: Value = serde_json::from_str(text).map_err(|_| {
        Error::config("Config file is not a JSON object; pass -c with a JSON object")
    })?;
    strip_json_strings(&mut value);
    let Some(object) = value.as_object() else {
        return Err(Error::config(
            "Config file is not a JSON object; pass -c with a JSON object",
        ));
    };
    if let Some(algo) = object.get("algo") {
        if !algo.is_null() {
            let name = algo
                .as_str()
                .ok_or_else(|| Error::config("Config algo must be a string"))?;
            ensure_verus(name, "Config")?;
        }
    }
    let (top_user, top_pass) = credentials(object, "", "x", "Config")?;
    let top_name = object.get("name").and_then(Value::as_str).unwrap_or("");
    let top_disabled = match object.get("disabled") {
        None | Some(Value::Null) => false,
        Some(value) => flag_on(value, "Config disabled")?,
    };
    let mut ignored = Vec::new();
    let global_trust = if from_url {
        note_ignored(&mut ignored, key_set(object, "trust-pool"), "trust-pool");
        false
    } else {
        json_switch(object, "trust-pool")?
    };
    let global_proxy = if from_url {
        note_ignored(&mut ignored, key_set(object, "proxy"), "proxy");
        None
    } else {
        json_proxy(object)?
    };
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
                return Err(Error::config("Config pools must be a list"));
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
                        return Err(Error::config(format!(
                            "Config pool {index} is not an object"
                        )));
                    };
                    if let Some(algo) = item.get("algo") {
                        if !algo.is_null() {
                            let name = algo.as_str().ok_or_else(|| {
                                Error::config(format!("Config pool {index} algo must be a string"))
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
                        &mut UrlIgnore {
                            from_url,
                            keys: &mut ignored,
                        },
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
        return Err(Error::config(format!(
            "Config pool list has {} entries; the limit is {}",
            pools.len(),
            crate::state::POOL_CAP
        )));
    }
    let mut defaults = FileDefaults::empty();
    defaults.pools = pools;
    defaults.wallet_specified = json_specifies_wallet(object);
    defaults.devices = json_devices(object)?;
    defaults.cpu = json_cpu_count(object)?;
    if from_url {
        note_ignored(&mut ignored, key_set(object, "api-bind"), "api-bind");
        note_ignored(&mut ignored, key_set(object, "api-allow"), "api-allow");
        note_ignored(&mut ignored, key_set(object, "background"), "background");
    } else {
        defaults.api_bind = json_bind(object)?;
        if let Some(text) = object.get("api-allow").and_then(Value::as_str) {
            defaults.api_allow = control::parse_allow(text)?;
        }
    }
    defaults.ignored = ignored;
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
                return Err(Error::config("Config timeout must be at least 1 second"));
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
    if !from_url {
        defaults.background = json_switch(object, "background")?;
    }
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

pub(in crate::config) fn parse_temp_c(value: &str, flag: &str) -> Result<u64, Error> {
    let parsed: u64 = value.parse().map_err(|_| {
        Error::config(format!(
            "Invalid {flag} value={value}; pass a whole number from 0 to 125"
        ))
    })?;
    if parsed > 125 {
        return Err(Error::config(format!(
            "Invalid {flag} value={value}; pass a whole number from 0 to 125"
        )));
    }
    Ok(parsed)
}

fn json_temp_limit(object: &Map<String, Value>, name: &str) -> Result<Option<f32>, Error> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let degrees = json_u64(value, name)?;
            if degrees > 125 {
                return Err(Error::config(format!(
                    "Config {name} must be a whole number from 0 to 125"
                )));
            }
            Ok((degrees > 0).then_some(degrees as f32))
        }
    }
}

fn json_temp_margin(object: &Map<String, Value>) -> Result<Option<f32>, Error> {
    match object.get("temp-resume-margin") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let degrees = json_u64(value, "temp-resume-margin")?;
            if degrees > 125 {
                return Err(Error::config(
                    "Config temp-resume-margin must be a whole number from 0 to 125",
                ));
            }
            Ok(Some(degrees as f32))
        }
    }
}

fn json_cpu_priority(object: &Map<String, Value>) -> Result<Option<u8>, Error> {
    match object.get("cpu-priority") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let Some(level) = number.as_u64().filter(|level| *level <= 5) else {
                return Err(Error::config(
                    "Config cpu-priority must be a whole number from 0 to 5",
                ));
            };
            Ok(Some(level as u8))
        }
        Some(_) => Err(Error::config(
            "Config cpu-priority must be a whole number from 0 to 5",
        )),
    }
}

fn json_mode(object: &Map<String, Value>) -> Result<(HashMode, bool), Error> {
    match object.get("mode") {
        None | Some(Value::Null) => Ok((HashMode::stock(), false)),
        Some(Value::String(text)) => Ok((parse_mode(text)?, true)),
        Some(_) => Err(Error::config(format!(
            "Config mode must be {}",
            hash::mode_choices()
        ))),
    }
}

fn opencl_batch_ok(count: u32) -> bool {
    (65536..=2_097_152).contains(&count) && count.is_power_of_two()
}

pub(in crate::config) fn parse_opencl_batch(value: &str) -> Result<u32, Error> {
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
    Err(Error::config(format!(
        "Invalid opencl-batch value={value}; pass a power of two from 65536 to 2097152"
    )))
}

fn json_opencl_batch(object: &Map<String, Value>) -> Result<Option<u32>, Error> {
    match object.get("opencl-batch") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let count = number.as_u64().ok_or_else(|| {
                Error::config("Config opencl-batch must be a power of two from 65536 to 2097152")
            })?;
            let count = u32::try_from(count).unwrap_or(0);
            if opencl_batch_ok(count) {
                Ok(Some(count))
            } else {
                Err(Error::config(
                    "Config opencl-batch must be a power of two from 65536 to 2097152",
                ))
            }
        }
        Some(Value::String(text)) => Ok(Some(parse_opencl_batch(text)?)),
        Some(_) => Err(Error::config(
            "Config opencl-batch must be a power of two from 65536 to 2097152",
        )),
    }
}

pub(in crate::config) fn parse_opencl_mode(value: &str) -> Result<OpenClMode, Error> {
    if value.eq_ignore_ascii_case("single") {
        Ok(OpenClMode::Single)
    } else if value.eq_ignore_ascii_case("lanes") {
        Ok(OpenClMode::Lanes)
    } else if value.eq_ignore_ascii_case("sparse") {
        Ok(OpenClMode::Sparse)
    } else {
        Err(Error::config(format!(
            "Invalid opencl-mode value={value}; pass {OPENCL_MODE_VALUES}"
        )))
    }
}

fn json_opencl_mode(object: &Map<String, Value>) -> Result<Option<OpenClMode>, Error> {
    match json_text(object, "opencl-mode")? {
        Some(text) => Ok(Some(parse_opencl_mode(&text)?)),
        None => Ok(None),
    }
}

pub(in crate::config) fn parse_mode(value: &str) -> Result<HashMode, Error> {
    if value.eq_ignore_ascii_case("portable") {
        return Ok(HashMode::Portable);
    }
    if value.eq_ignore_ascii_case("lanes") && hash::CpuMode::from_name("lanes").is_none() {
        return Err(Error::config("Lanes is not in this build"));
    }
    if value.eq_ignore_ascii_case("single") && hash::CpuMode::from_name("single").is_none() {
        return Ok(HashMode::SingleFallback);
    }
    match hash::CpuMode::from_name(value) {
        Some(mode) => Ok(HashMode::Cpu(mode)),
        None => Err(Error::config(format!(
            "Invalid mode value={value}; pass {}",
            hash::mode_choices()
        ))),
    }
}

pub(in crate::config) fn parse_proxy_cfg(text: &str) -> Result<crate::socks::Proxy, Error> {
    crate::socks::parse_proxy(text).map_err(|err| Error::config(err.message()))
}

fn json_proxy(object: &Map<String, Value>) -> Result<Option<crate::socks::Proxy>, Error> {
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
) -> Result<Vec<PoolSpec>, Error> {
    let Some(url) = object.get("url").and_then(Value::as_str) else {
        return Ok(Vec::new());
    };
    if url.is_empty() {
        return Err(Error::config("Config url is empty"));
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

/// A URL config records security keys it refuses to apply.
struct UrlIgnore<'a> {
    from_url: bool,
    keys: &'a mut Vec<String>,
}

fn pool_from_object(
    item: &Map<String, Value>,
    fallback_user: &str,
    fallback_pass: &str,
    index: usize,
    global_trust: bool,
    global_proxy: &Option<crate::socks::Proxy>,
    ignore: &mut UrlIgnore<'_>,
) -> Result<PoolSpec, Error> {
    let url = item
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::config(format!("Config pool {index} is missing a url")))?;
    if url.is_empty() {
        return Err(Error::config(format!("Config pool {index} url is empty")));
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
            return Err(Error::config(format!(
                "Config pool {index} name must be a string"
            )))
        }
    };
    let disabled = match item.get("disabled") {
        None | Some(Value::Null) => false,
        Some(value) => flag_on(value, &format!("Config pool {index} disabled"))?,
    };
    let time_limit = optional_count(item.get("time-limit"), "time-limit")?;
    let shares_limit = optional_count(item.get("shares-limit"), "shares-limit")?;
    let trust_pool = if ignore.from_url {
        note_ignored(ignore.keys, key_set(item, "trust-pool"), "trust-pool");
        false
    } else {
        match json_flag(
            item,
            "trust-pool",
            &format!("Config pool {index} trust-pool"),
        )? {
            Some(value) => value,
            None => global_trust,
        }
    };
    let proxy = if ignore.from_url {
        note_ignored(ignore.keys, key_set(item, "proxy"), "proxy");
        None
    } else {
        match json_text(item, "proxy")? {
            Some(text) => Some(parse_proxy_cfg(&text)?),
            None => global_proxy.clone(),
        }
    };
    let endpoint = crate::stratum::parse_pool_url(url, &user, &pass, false)
        .map_err(|err| Error::config(format!("Config pool {index} url: {err}")))?;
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
) -> Result<(String, String), Error> {
    let mut user = match item.get("user") {
        None | Some(Value::Null) => fallback_user.to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => return Err(Error::config(format!("{label} user must be a string"))),
    };
    let mut pass = match item.get("pass") {
        None | Some(Value::Null) => fallback_pass.to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => return Err(Error::config(format!("{label} pass must be a string"))),
    };
    if let Some(value) = item.get("userpass") {
        if !value.is_null() {
            let text = value
                .as_str()
                .ok_or_else(|| Error::config(format!("{label} userpass must be a string")))?;
            let (next_user, next_pass) = split_userpass(text, &format!("{label} userpass"))?;
            user = next_user;
            pass = next_pass;
        }
    }
    Ok((user, pass))
}

fn key_set(object: &Map<String, Value>, key: &str) -> bool {
    object.get(key).is_some_and(|value| !value.is_null())
}

fn note_ignored(ignored: &mut Vec<String>, present: bool, key: &str) {
    if present && !ignored.iter().any(|item| item == key) {
        ignored.push(key.to_string());
    }
}

fn json_text(object: &Map<String, Value>, key: &str) -> Result<Option<String>, Error> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.is_empty() => Ok(Some(value.clone())),
        Some(_) => Err(Error::config(format!(
            "Config {key} must be a non-empty string"
        ))),
    }
}

fn json_flag(object: &Map<String, Value>, key: &str, label: &str) -> Result<Option<bool>, Error> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(flag_on(value, label)?)),
    }
}

fn json_switch(object: &Map<String, Value>, key: &str) -> Result<bool, Error> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(value) => flag_on(value, &format!("Config {key}")),
    }
}

fn flag_on(value: &Value, label: &str) -> Result<bool, Error> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Number(number) => {
            if let Some(parsed) = number.as_i64() {
                return Ok(parsed != 0);
            }
            if let Some(parsed) = number.as_u64() {
                return Ok(parsed != 0);
            }
            Err(Error::config(format!("{label} must be true or false")))
        }
        Value::String(text) => {
            if text.eq_ignore_ascii_case("true") {
                Ok(true)
            } else if text.eq_ignore_ascii_case("false") {
                Ok(false)
            } else if let Ok(parsed) = text.parse::<i64>() {
                Ok(parsed != 0)
            } else {
                Err(Error::config(format!("{label} must be true or false")))
            }
        }
        _ => Err(Error::config(format!("{label} must be true or false"))),
    }
}

fn json_bind(object: &Map<String, Value>) -> Result<Option<Option<control::Bind>>, Error> {
    let Some(value) = object.get("api-bind") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return Err(Error::config("Config api-bind must be a string")),
    };
    Ok(Some(control::parse_bind(&text)?))
}

fn json_devices(object: &Map<String, Value>) -> Result<Option<Vec<u32>>, Error> {
    let Some(value) = object.get("devices") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return Err(Error::config("Config devices must be indexes such as 0,2")),
    };
    Ok(Some(parse_gpu_list(&text)?))
}

/// CPU workers. `"cpu"` and `"threads"` are the same setting as `--cpu`.
/// `"cpu"` wins when both are present. Neither key selects a GPU.
fn json_cpu_count(object: &Map<String, Value>) -> Result<Option<usize>, Error> {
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

fn optional_count(value: Option<&Value>, name: &str) -> Result<Option<u64>, Error> {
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

fn json_usize(value: &Value, name: &str) -> Result<usize, Error> {
    let number = json_u64(value, name)?;
    usize::try_from(number).map_err(|_| Error::config(format!("Config {name} is out of range")))
}

fn json_u64(value: &Value, name: &str) -> Result<u64, Error> {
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
    .ok_or_else(|| Error::config(format!("Config {name} must be a whole number")))
}

fn json_i64(value: &Value, name: &str) -> Result<i64, Error> {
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
    parsed.ok_or_else(|| Error::config(format!("Config {name} must be a whole number")))
}

/// A GPU list is digits with commas and dashes, such as `0`, `0,2`, or `0,2-4`.
pub(in crate::config) fn is_gpu_list(text: &str) -> bool {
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
pub(in crate::config) fn parse_gpu_list(text: &str) -> Result<Vec<u32>, Error> {
    let mut out = Vec::new();
    for part in text.split(',') {
        if part.is_empty() {
            return Err(Error::config(format!(
                "GPU list value={text} has an empty entry; use indexes such as 0,2 or 0,1,3"
            )));
        }
        let index = if let Some((left, right)) = part.split_once('-') {
            let start = parse_gpu_index(left, text)?;
            let end = parse_gpu_index(right, text)?;
            if end < start {
                return Err(Error::config(format!(
                    "GPU range {start}-{end} is reversed; put the lower index first"
                )));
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
        return Err(Error::config(format!(
            "GPU list value={text} names no device"
        )));
    }
    Ok(out)
}

fn parse_gpu_index(text: &str, list: &str) -> Result<u32, Error> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Error::config(format!(
            "GPU list value={list} bad_entry={text}"
        )));
    }
    let value: u32 = text
        .parse()
        .map_err(|_| Error::config(format!("GPU list value={list} bad_entry={text}")))?;
    if value >= MAX_GPU_INDEX {
        return Err(Error::config(format!(
            "GPU index {value} is outside 0 to {}; use an index from 0 to {}",
            MAX_GPU_INDEX - 1,
            MAX_GPU_INDEX - 1
        )));
    }
    Ok(value)
}

fn push_gpu_index(out: &mut Vec<u32>, value: u32) {
    if !out.contains(&value) {
        out.push(value);
    }
}

pub(in crate::config) fn parse_cpu_priority(value: &str) -> Result<u8, Error> {
    let parsed = value.parse::<u8>().ok().filter(|level| *level <= 5);
    parsed.ok_or_else(|| {
        Error::config(format!(
            "Invalid cpu-priority value={value}; pass a whole number from 0 to 5"
        ))
    })
}

pub(in crate::config) fn parse_lanes_width(value: &str) -> Result<u32, Error> {
    let bad = |shown: &str| {
        Error::config(format!(
            "Invalid lanes-width value={shown}; pass an integer from 8 to 64"
        ))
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
