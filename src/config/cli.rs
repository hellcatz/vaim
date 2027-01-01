// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Command-line parsing. A flag overrides the same key in the config file.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::file::{
    check_resume_margin, check_threads, default_cpu_count, default_pools, ensure_verus,
    is_gpu_list, load_file, parse_cpu_priority, parse_gpu_list, parse_lanes_width, parse_mode,
    parse_opencl_batch, parse_opencl_mode, parse_proxy_cfg, parse_retries, parse_seconds,
    parse_temp_c, parse_threads, pick, split_userpass, url_has_wallet, url_wallet, Background,
    Config, GpuPlan, HashMode, FOUNDATION_WALLET,
};
use crate::control;
use crate::error::Error;
use crate::log;
use crate::state::{GiveUp, PoolSpec};

enum DevicePick {
    None,
    Bare,
    List(Vec<u32>),
}

/// Set on the detached child. A config `background` flag must not detach again,
/// or the child would leave the log and start another process.
pub(crate) const DETACHED_ENV: &str = "VAIM_DETACHED";

pub(crate) fn wants_detach(background: &Background, already: bool) -> bool {
    !already && !matches!(background, Background::Off)
}

pub(crate) enum Cli {
    /// `None` is the full help. `Some` is `vaim --help OPTION`.
    Help(Option<String>),
    Version,
    /// `--opencl-platform`, when the user named one.
    Devices(Option<String>),
    /// Boxed so `Cli` stays under clippy's enum size limit once `Config` holds a log path.
    Run(Box<Config>),
}

pub(crate) fn parse_args(mut args: Vec<String>) -> Result<Cli, Error> {
    for arg in &mut args {
        *arg = log::printable_ascii(arg);
    }
    let secrets = take_secret_file()?;
    let mut urls = Vec::new();
    let mut wallet = String::new();
    let mut wallet_set = false;
    let mut password = secrets.password.clone().unwrap_or_else(|| "x".to_string());
    let mut password_set = secrets.password.is_some();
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
            return Err(Error::config(format!(
                "Unknown argument arg={name}; run vaim --help"
            )));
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
                    return Err(Error::config("Timeout must be at least 1 second"));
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
                return Err(Error::config(format!(
                    "Unknown argument arg={name}; run vaim --help"
                )))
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
    if threads == 0 && matches!(gpus, GpuPlan::Off) {
        return Err(Error::config(
            "Nothing to mine; CPU workers are off and no GPU is selected",
        ));
    }
    let control = pick(bind_set, bind, file.api_bind.unwrap_or_default());
    let control_allow = pick(allow_set, allow, file.api_allow);
    if let Some(bind) = control {
        if !bind.addr.is_loopback() && control_allow.is_empty() {
            return Err(Error::config(format!(
                "Control socket {}:{} is not loopback and api-allow is empty",
                bind.addr, bind.port
            )));
        }
    }

    for (index, url) in urls.iter_mut().enumerate() {
        if let Some(Some(pass)) = secrets.url_passwords.get(index) {
            *url = restore_url_password(url, pass);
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
    let mut proxy_default = if proxy_set {
        let proxy = parse_proxy_cfg(&proxy_text)?;
        for spec in &mut pools {
            spec.proxy = Some(proxy.clone());
        }
        Some(proxy)
    } else {
        file.proxy.clone()
    };
    if let (Some(user), Some(pass)) = (&secrets.proxy_user, &secrets.proxy_pass) {
        if let Some(proxy) = proxy_default.as_mut() {
            fill_proxy_secret(proxy, user, pass);
        }
        for spec in &mut pools {
            if let Some(proxy) = spec.proxy.as_mut() {
                fill_proxy_secret(proxy, user, pass);
            }
        }
    }
    if pools.is_empty() || pools.iter().all(|spec| spec.disabled) {
        return Err(Error::config(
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
        return Err(Error::config("Lanes is not in this build"));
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

fn stratum_required() -> Error {
    Error::config("Stratum is required; this miner does not use getwork")
}

fn reject_value(flag: &str, inline: &Option<String>) -> Result<(), Error> {
    if inline.is_some() {
        return Err(Error::config(format!("{flag} does not take a value")));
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
) -> Result<Background, Error> {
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

fn background_from_value(flag: &str, value: &str) -> Result<Background, Error> {
    if value.is_empty() {
        return Err(Error::config(format!("Missing value for flag={flag}")));
    }
    if value == "default" {
        Ok(Background::BesideBinary)
    } else {
        Ok(Background::Path(PathBuf::from(value)))
    }
}

/// Path of the mode 0600 file that holds secrets for one detached child.
pub(crate) const SECRET_ENV: &str = "VAIM_SECRET_FILE";

struct LaunchSecrets {
    password: Option<String>,
    url_passwords: Vec<Option<String>>,
    proxy_user: Option<String>,
    proxy_pass: Option<String>,
}

pub(crate) struct ChildLaunch {
    pub(crate) args: Vec<String>,
    pub(crate) secret_file: Option<PathBuf>,
}

fn secret_has_break(value: &str) -> bool {
    value
        .bytes()
        .any(|byte| byte == b'\n' || byte == b'\r' || byte == 0)
}

fn ensure_secret(value: &str) -> Result<(), Error> {
    if secret_has_break(value) {
        return Err(Error::config(
            "A background launch cannot carry a secret that contains a line break",
        ));
    }
    Ok(())
}

/// Drop a `:password` userinfo. The wallet, when present, stays in the URL.
fn strip_url_password(url: &str) -> (String, Option<String>) {
    let (prefix, rest) = match url.find("://") {
        Some(index) => (&url[..index + 3], &url[index + 3..]),
        None => ("", url),
    };
    let Some(at) = rest.rfind('@') else {
        return (url.to_string(), None);
    };
    let userinfo = &rest[..at];
    let hostport = &rest[at + 1..];
    let Some((user, pass)) = userinfo.split_once(':') else {
        return (url.to_string(), None);
    };
    if pass.is_empty() {
        return (url.to_string(), None);
    }
    let kept = if user.is_empty() {
        format!("{prefix}{hostport}")
    } else {
        format!("{prefix}{user}@{hostport}")
    };
    (kept, Some(pass.to_string()))
}

fn restore_url_password(url: &str, password: &str) -> String {
    let (prefix, rest) = match url.find("://") {
        Some(index) => (&url[..index + 3], &url[index + 3..]),
        None => ("", url),
    };
    let Some(at) = rest.rfind('@') else {
        return url.to_string();
    };
    let user = &rest[..at];
    let hostport = &rest[at + 1..];
    format!("{prefix}{user}:{password}@{hostport}")
}

fn strip_proxy_userinfo(raw: &str) -> (String, Option<String>, Option<String>) {
    let (prefix, rest) = match raw.find("://") {
        Some(index) => (&raw[..index + 3], &raw[index + 3..]),
        None => ("", raw),
    };
    let Some(at) = rest.rfind('@') else {
        return (raw.to_string(), None, None);
    };
    let userinfo = &rest[..at];
    let hostport = &rest[at + 1..];
    let Some((user, pass)) = userinfo.split_once(':') else {
        return (raw.to_string(), None, None);
    };
    if user.is_empty() || pass.is_empty() {
        return (raw.to_string(), None, None);
    }
    (
        format!("{prefix}{hostport}"),
        Some(user.to_string()),
        Some(pass.to_string()),
    )
}

fn create_secret_file(path: &Path) -> Result<File, Error> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options
        .open(path)
        .map_err(|err| Error::io("main", format!("Cannot store background secrets: {err}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|err| Error::io("main", format!("Cannot store background secrets: {err}")))?;
    }
    Ok(file)
}

fn write_secret_file(secrets: &LaunchSecrets) -> Result<PathBuf, Error> {
    let path = std::env::temp_dir().join(format!("vaim-secrets-{}", std::process::id()));
    let mut body = String::new();
    if let Some(password) = &secrets.password {
        body.push_str("password=");
        body.push_str(password);
        body.push('\n');
    }
    for (index, password) in secrets.url_passwords.iter().enumerate() {
        let Some(password) = password else {
            continue;
        };
        body.push_str(&format!("url-{index}={password}\n"));
    }
    if let Some(user) = &secrets.proxy_user {
        body.push_str("proxy-user=");
        body.push_str(user);
        body.push('\n');
    }
    if let Some(pass) = &secrets.proxy_pass {
        body.push_str("proxy-pass=");
        body.push_str(pass);
        body.push('\n');
    }
    let mut file = create_secret_file(&path)?;
    std::io::Write::write_all(&mut file, body.as_bytes()).map_err(|err| {
        let _ = std::fs::remove_file(&path);
        Error::io("main", format!("Cannot store background secrets: {err}"))
    })?;
    Ok(path)
}

fn take_secret_file() -> Result<LaunchSecrets, Error> {
    let Some(path) = std::env::var_os(SECRET_ENV) else {
        return Ok(LaunchSecrets {
            password: None,
            url_passwords: Vec::new(),
            proxy_user: None,
            proxy_pass: None,
        });
    };
    let path = PathBuf::from(&path);
    let text = std::fs::read_to_string(&path)
        .map_err(|err| Error::io("main", format!("Cannot read background secrets: {err}")))?;
    let _ = std::fs::remove_file(&path);
    // SAFETY: startup thread, before any worker. This removes the path, not a secret.
    unsafe {
        std::env::remove_var(SECRET_ENV);
    }
    let mut secrets = LaunchSecrets {
        password: None,
        url_passwords: Vec::new(),
        proxy_user: None,
        proxy_pass: None,
    };
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.to_string();
        if let Some(index) = key.strip_prefix("url-") {
            let Ok(index) = index.parse::<usize>() else {
                continue;
            };
            if secrets.url_passwords.len() <= index {
                secrets.url_passwords.resize(index + 1, None);
            }
            secrets.url_passwords[index] = Some(value);
            continue;
        }
        match key {
            "password" => secrets.password = Some(value),
            "proxy-user" => secrets.proxy_user = Some(value),
            "proxy-pass" => secrets.proxy_pass = Some(value),
            _ => {}
        }
    }
    Ok(secrets)
}

fn fill_proxy_secret(proxy: &mut crate::socks::Proxy, user: &str, pass: &str) {
    if proxy.username.is_none() {
        proxy.username = Some(user.to_string());
        proxy.password = Some(pass.to_string());
    }
}

/// Args for the detached child. Secrets are removed and written to a 0600 file.
/// The background flag is removed so the child does not detach again.
pub(crate) fn prepare_child_launch(args: &[String]) -> Result<ChildLaunch, Error> {
    let mut kept = Vec::new();
    let mut index = 0;
    let mut password = None;
    let mut url_passwords = Vec::new();
    let mut proxy_user = None;
    let mut proxy_pass = None;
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
        if matches!(name.as_str(), "-p" | "--pwd" | "--pass" | "--password") {
            let value = flag_value(args, &mut index, &name, inline)?;
            ensure_secret(&value)?;
            password = Some(value);
            continue;
        }
        if matches!(name.as_str(), "-O" | "--userpass") {
            let value = flag_value(args, &mut index, &name, inline)?;
            let (user, pass) = split_userpass(&value, "userpass")?;
            ensure_secret(&pass)?;
            password = Some(pass);
            kept.push("-u".to_string());
            kept.push(user);
            continue;
        }
        if matches!(name.as_str(), "-o" | "--url" | "--pool") {
            let value = flag_value(args, &mut index, &name, inline)?;
            let (stripped, pass) = strip_url_password(&value);
            if let Some(pass) = pass {
                ensure_secret(&pass)?;
                url_passwords.push(Some(pass));
            } else {
                url_passwords.push(None);
            }
            kept.push(name);
            kept.push(stripped);
            continue;
        }
        if matches!(name.as_str(), "-x" | "--proxy") {
            let value = flag_value(args, &mut index, &name, inline)?;
            let (stripped, user, pass) = strip_proxy_userinfo(&value);
            if let (Some(user), Some(pass)) = (user, pass) {
                ensure_secret(&user)?;
                ensure_secret(&pass)?;
                proxy_user = Some(user);
                proxy_pass = Some(pass);
            }
            kept.push(name);
            kept.push(stripped);
            continue;
        }
        kept.push(args[index].clone());
        index += 1;
    }
    let secrets = LaunchSecrets {
        password,
        url_passwords,
        proxy_user,
        proxy_pass,
    };
    let has_secret = secrets.password.is_some()
        || secrets.proxy_user.is_some()
        || secrets.url_passwords.iter().any(|item| item.is_some());
    let secret_file = if has_secret {
        Some(write_secret_file(&secrets)?)
    } else {
        None
    };
    Ok(ChildLaunch {
        args: kept,
        secret_file,
    })
}

pub(crate) fn background_log_path(background: &Background) -> Result<PathBuf, Error> {
    match background {
        Background::BesideBinary => {
            let exe = std::env::current_exe().map_err(|err| {
                Error::io(
                    "main",
                    format!("Cannot find this program to place vaim.log: {err}"),
                )
            })?;
            let dir = exe.parent().ok_or_else(|| {
                Error::io(
                    "main",
                    "Cannot find the directory beside this program for vaim.log",
                )
            })?;
            Ok(dir.join("vaim.log"))
        }
        Background::Path(path) => Ok(path.clone()),
        Background::Off | Background::Discard => Err(Error::internal(
            "main",
            "Background log was requested without a path",
        )),
    }
}

pub(crate) fn open_background_log(path: &Path) -> Result<File, Error> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    // A symlink is refused where the platform can say so. Mode 0600 is
    // requested at create and set again so the process umask cannot widen it.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path).map_err(|err| {
        Error::io(
            "main",
            format!("Cannot open background log {}: {err}", path.display()),
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|err| {
                Error::io(
                    "main",
                    format!("Cannot open background log {}: {err}", path.display()),
                )
            })?;
    }
    Ok(file)
}

fn flag_value(
    args: &[String],
    index: &mut usize,
    flag: &str,
    inline: Option<String>,
) -> Result<String, Error> {
    if let Some(value) = inline {
        *index += 1;
        if value.is_empty() {
            return Err(Error::config(format!("Missing value for flag={flag}")));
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
) -> Result<Option<usize>, Error> {
    if let Some(value) = inline {
        *index += 1;
        if value.is_empty() {
            return Err(Error::config("Missing value for flag=--cpu"));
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
) -> Result<DevicePick, Error> {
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
            return Err(Error::config(format!(
                "Device name value={next} is not a device index; use indexes such as 0,1,3-5"
            )));
        }
    }
    Ok(DevicePick::Bare)
}

fn take_lanes_width(
    args: &[String],
    index: &mut usize,
    inline: Option<String>,
) -> Result<u32, Error> {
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

fn next_value(args: &[String], index: &mut usize, flag: &str) -> Result<String, Error> {
    *index += 1;
    let value = args
        .get(*index)
        .cloned()
        .ok_or_else(|| Error::config(format!("Missing value for flag={flag}")))?;
    *index += 1;
    Ok(value)
}
