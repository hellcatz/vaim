// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! vaim text control socket.
//!
//! One command per connection. The reply is `key=value` records and a trailing
//! NUL. An unknown command closes with no body. There is no password. The
//! socket is off unless a bind names an address. A non-loopback address needs
//! an allow list. An empty allow list accepts every peer that can connect and
//! does not change the miner. `W:` and a bare address may quit, seturl,
//! switchpool, pause, and resume. `R:` may read. A peer that is not on the
//! list gets no reply. A taken port stays down.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::error::Error;
use crate::log;
use crate::state::{Shared, Snapshot};
use crate::stratum;

/// A line longer than this is dropped. It is not run as a command.
const MAX_LINE: usize = 8192;

/// Connections handled at once. A later connection is closed.
const CLIENT_CAP: usize = 8;

/// Port used when a bind gives an address and no port.
pub const DEFAULT_PORT: u16 = 4068;

const READ_COMMANDS: &[&str] = &[
    "summary", "threads", "pool", "histo", "hwinfo", "meminfo", "scanlog", "sensors",
];

const WRITE_COMMANDS: &[&str] = &["seturl", "switchpool", "pause", "resume", "quit"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bind {
    pub addr: Ipv4Addr,
    pub port: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteAllow {
    network: Ipv4Addr,
    prefix: u8,
    /// False for an `R:` entry. That host may connect and may not change the miner.
    write: bool,
}

impl WriteAllow {
    fn matches(&self, ip: Ipv4Addr) -> bool {
        if self.prefix == 0 {
            return true;
        }
        let shift = 32 - u32::from(self.prefix);
        let mask = u32::MAX << shift;
        (u32::from(ip) & mask) == (u32::from(self.network) & mask)
    }
}

pub fn parse_bind(value: &str) -> Result<Option<Bind>, Error> {
    if value == "0" {
        return Ok(None);
    }
    if !value.contains(':') {
        if let Ok(addr) = value.parse::<Ipv4Addr>() {
            return Ok(Some(Bind {
                addr,
                port: DEFAULT_PORT,
            }));
        }
    }
    let (addr, port_text) = if let Some((host, port)) = value.rsplit_once(':') {
        let addr = host.parse::<Ipv4Addr>().map_err(|_| bind_error(value))?;
        (addr, port)
    } else {
        (Ipv4Addr::LOCALHOST, value)
    };
    let port: u16 = port_text.parse().map_err(|_| bind_error(value))?;
    if port == 0 {
        return Ok(None);
    }
    Ok(Some(Bind { addr, port }))
}

fn bind_error(value: &str) -> Error {
    Error::config(format!(
        "Invalid command bind value={value}; use a port such as 4068 or an address such as 127.0.0.1:4068"
    ))
}

pub fn parse_allow(value: &str) -> Result<Vec<WriteAllow>, Error> {
    if value.trim().is_empty() {
        return Err(allow_error(value));
    }
    let mut out = Vec::new();
    for entry in value.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err(allow_error(value));
        }
        let (spec, write) = if let Some(rest) = entry
            .strip_prefix("R:")
            .or_else(|| entry.strip_prefix("r:"))
        {
            (rest, false)
        } else {
            let spec = entry
                .strip_prefix("W:")
                .or_else(|| entry.strip_prefix("w:"))
                .unwrap_or(entry);
            (spec, true)
        };
        out.push(parse_allow_spec(spec, entry, write)?);
    }
    Ok(out)
}

fn parse_allow_spec(spec: &str, entry: &str, write: bool) -> Result<WriteAllow, Error> {
    if spec == "0/0" {
        return Ok(WriteAllow {
            network: Ipv4Addr::UNSPECIFIED,
            prefix: 0,
            write,
        });
    }
    let (addr_text, prefix) = if let Some((addr, bits)) = spec.split_once('/') {
        let bits: u8 = bits.parse().map_err(|_| allow_error(entry))?;
        if bits > 32 {
            return Err(allow_error(entry));
        }
        (addr, bits)
    } else {
        (spec, 32)
    };
    let network = addr_text
        .parse::<Ipv4Addr>()
        .map_err(|_| allow_error(entry))?;
    Ok(WriteAllow {
        network,
        prefix,
        write,
    })
}

fn allow_error(value: &str) -> Error {
    Error::config(format!(
        "Allow entry value={value} is not an address; use ip, ip/prefix, W:ip, R:ip, or 0/0"
    ))
}

/// An empty list accepts every peer that reached this socket. A list accepts
/// only the named IPv4 hosts.
pub fn connection_allowed(peer: IpAddr, allow: &[WriteAllow]) -> bool {
    if allow.is_empty() {
        return true;
    }
    match peer {
        IpAddr::V4(ip) => allow.iter().any(|entry| entry.matches(ip)),
        IpAddr::V6(_) => false,
    }
}

/// An empty list is read-only. The longest matching prefix wins. `R:` on that
/// prefix forces read-only, including when a shorter entry is `W:`.
pub fn writes_allowed(peer: IpAddr, allow: &[WriteAllow]) -> bool {
    if allow.is_empty() {
        return false;
    }
    let IpAddr::V4(ip) = peer else {
        return false;
    };
    let mut best: Option<&WriteAllow> = None;
    for entry in allow {
        if !entry.matches(ip) {
            continue;
        }
        match best {
            None => best = Some(entry),
            Some(current) if entry.prefix > current.prefix => best = Some(entry),
            Some(current) if entry.prefix == current.prefix && !entry.write && current.write => {
                best = Some(entry);
            }
            Some(_) => {}
        }
    }
    best.is_some_and(|entry| entry.write)
}

pub fn serve(shared: Arc<Shared>, addr: Ipv4Addr, port: u16, allow: Vec<WriteAllow>) {
    let listener = match TcpListener::bind((addr, port)) {
        Ok(listener) => listener,
        Err(err) => {
            // Scripts hardcode 4068. A taken port stays down; do not try the next one.
            log::error(
                "api",
                &format!("Cannot listen port={port}; the control socket stays down: {err}"),
            );
            return;
        }
    };
    log::info("api", &format!("Listening control socket {addr}:{port}"));
    serve_listener(listener, shared, &allow);
}

fn serve_listener(listener: TcpListener, shared: Arc<Shared>, allow: &[WriteAllow]) {
    listener.set_nonblocking(true).ok();
    let inflight = Arc::new(AtomicUsize::new(0));
    loop {
        if shared.shutdown.load(Ordering::Relaxed) {
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                if !reserve_client(&inflight) {
                    drop(stream);
                    continue;
                }
                let shared = Arc::clone(&shared);
                let allow = allow.to_vec();
                let slot = Arc::clone(&inflight);
                if let Err(err) = thread::Builder::new()
                    .name("control-client".to_string())
                    .spawn(move || {
                        let _slot = ClientSlot(slot);
                        handle_client(stream, &shared, &allow);
                    })
                {
                    inflight.fetch_sub(1, Ordering::Relaxed);
                    log::error(
                        "api",
                        &format!(
                            "Cannot start a control client thread; the connection was dropped: {err}"
                        ),
                    );
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(200));
            }
            Err(err) => {
                log::error(
                    "api",
                    &format!(
                        "Accept failed; restart vaim if the control socket is still needed: {err}"
                    ),
                );
                break;
            }
        }
    }
}

fn reserve_client(inflight: &AtomicUsize) -> bool {
    loop {
        let current = inflight.load(Ordering::Relaxed);
        if current >= CLIENT_CAP {
            return false;
        }
        if inflight
            .compare_exchange_weak(current, current + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return true;
        }
    }
}

/// Releases one client slot when the handler thread ends, including a panic.
struct ClientSlot(Arc<AtomicUsize>);

impl Drop for ClientSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn handle_client(mut stream: TcpStream, shared: &Shared, allow: &[WriteAllow]) {
    // Windows copies the listener's non-blocking mode onto this socket.
    // The command read has to block until a line arrives or the timeout fires.
    let _ = stream.set_nonblocking(false);
    let writes = match stream.peer_addr() {
        Ok(addr) => {
            if !connection_allowed(addr.ip(), allow) {
                return;
            }
            writes_allowed(addr.ip(), allow)
        }
        Err(_) if allow.is_empty() => false,
        Err(_) => return,
    };
    let Some(line) = read_command(&mut stream) else {
        return;
    };
    if let Some(body) = reply(&line, shared, writes) {
        let _ = stream.write_all(&body);
    }
}

/// One line, or nothing when the peer sends no newline before the cap or the timeout.
fn read_command(stream: &mut TcpStream) -> Option<String> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    let mut eof = false;
    loop {
        if buf.len() >= MAX_LINE {
            return None;
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                eof = true;
                break;
            }
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.contains(&b'\n') {
                    break;
                }
                if buf.len() >= MAX_LINE {
                    return None;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    if !eof && !buf.contains(&b'\n') {
        return None;
    }
    let text = String::from_utf8_lossy(&buf);
    let line = text.split('\n').next().unwrap_or("");
    Some(line.trim_end_matches('\r').to_string())
}

fn reply(raw: &str, shared: &Shared, writes: bool) -> Option<Vec<u8>> {
    let line = raw.trim_end_matches(['\r', '\n']);
    let (cmd, param) = split_command(line);
    let text = dispatch(cmd, param, shared, writes)?;
    let mut bytes = text.into_bytes();
    bytes.push(0);
    Some(bytes)
}

fn split_command(line: &str) -> (&str, &str) {
    match line.split_once('|') {
        Some((cmd, rest)) => (cmd, rest.strip_suffix('|').unwrap_or(rest)),
        None => (line, ""),
    }
}

fn dispatch(cmd: &str, param: &str, shared: &Shared, writes: bool) -> Option<String> {
    if matches!(cmd, "quit" | "seturl" | "switchpool" | "pause" | "resume") && !writes {
        return None;
    }
    match cmd {
        "summary" => Some(summary_text(&shared.snapshot())),
        "threads" => Some(threads_text(&shared.snapshot())),
        "pool" => Some(pool_text(&shared.snapshot(), param)),
        "histo" | "scanlog" => Some(String::new()),
        "hwinfo" => Some(hwinfo_text(shared)),
        "meminfo" => Some("STATS=0;HASHLOG=0;MEM=0|".to_string()),
        "sensors" => Some(crate::sensors::sensors_payload(&shared.sensors_report())),
        "help" => Some(help_text(writes)),
        "quit" => {
            shared.request_shutdown();
            Some("bye|".to_string())
        }
        "seturl" => Some(seturl(shared, param)),
        "switchpool" => Some(switchpool(shared, param)),
        "pause" => Some(hold_text(shared, param, true)),
        "resume" => Some(hold_text(shared, param, false)),
        _ => None,
    }
}

fn summary_text(snap: &Snapshot) -> String {
    let views = &snap.pool_views;
    let solved: u64 = views.iter().map(|pool| pool.solved).sum();
    let accepted: u64 = views.iter().map(|pool| pool.accepted).sum();
    let rejected: u64 = views.iter().map(|pool| pool.rejected).sum();
    let stale: u64 = views.iter().map(|pool| pool.stale).sum();
    let wait: u64 = views.iter().map(|pool| pool.wait_secs).sum();
    let best = views.iter().fold(0.0, |best, pool| pool.best.max(best));
    let active = views.get(snap.active_pool);
    let diff = active.map(|pool| pool.net_diff).unwrap_or(0.0);
    let height = active.map(|pool| pool.height).unwrap_or(0);
    let pools = views.len();
    format!(
        "NAME=vaim;VER={};API=1.9;ALGO=verus;GPUS={};KHS={};SOLV={solved};ACC={accepted};\
         REJ={rejected};ACCMN={};DIFF={};BEST={};NETKHS=0;POOLS={pools};WAIT={wait};\
         UPTIME={};STALE={stale};H={height};TS={}|",
        env!("CARGO_PKG_VERSION"),
        snap.solvers.len(),
        khs_text(snap.total_mhs_now),
        accmn_text(accepted, snap.uptime),
        stratum::diff_text(diff),
        stratum::diff_text(best),
        snap.uptime,
        snap.time,
    )
}

fn pool_text(snap: &Snapshot, param: &str) -> String {
    let index = if param.is_empty() {
        snap.active_pool
    } else {
        match param.parse::<usize>() {
            Ok(index) => index,
            Err(_) => return String::new(),
        }
    };
    let Some(pool) = snap.pool_views.get(index) else {
        return String::new();
    };
    let [label, url, user, job] =
        control_pool_fields(&pool.name, &pool.url, &pool.wallet, &pool.job_id);
    let (n2sz, n2) = extranonce_fields(&pool.extranonce);
    let ping = if pool.latency_ms < 0 {
        0
    } else {
        pool.latency_ms
    };
    // The active row is the session the snapshot keeps: disconnects survive a
    // drop, uptime starts at the first job, and last-share is process uptime
    // until a result lands. Another row keeps the counters frozen on that pool.
    let (disco, uptime, last) = if index == snap.active_pool {
        (snap.disconnects, snap.pool_uptime, snap.last_share_secs)
    } else {
        (pool.disconnects, pool.uptime, pool.last_share_secs)
    };
    format!(
        "POOL={label};ALGO=verus;URL={url};USER={user};SOLV={};ACC={};REJ={};STALE={};H={};\
         JOB={job};DIFF={};BEST={};N2SZ={n2sz};N2={n2};PING={ping};DISCO={disco};WAIT={};\
         UPTIME={uptime};LAST={last}|",
        pool.solved,
        pool.accepted,
        pool.rejected,
        pool.stale,
        pool.height,
        stratum::diff_text(pool.share_diff),
        stratum::diff_text(pool.best),
        pool.wait_secs,
    )
}

fn threads_text(snap: &Snapshot) -> String {
    let mut out = String::new();
    for (index, (name, _)) in snap.solvers.iter().enumerate() {
        let speed = snap
            .solvers_now
            .get(index)
            .map(|(_, rate)| *rate)
            .unwrap_or(0.0);
        let accepted = snap.solvers_accepted.get(index).copied().unwrap_or(0);
        let watch = snap
            .sensors
            .workers
            .iter()
            .find(|worker| worker.index == index);
        let paused = watch.and_then(|worker| worker.paused_reason.as_deref());
        let zero = watch.is_some_and(|worker| worker.zero_hashrate);
        let throttled = watch.is_some_and(|worker| worker.throttled);
        out.push_str(&format!(
            "GPU={index};CARD={name};KHS={};ACC={accepted};PAUSED={};ZERO={};THROTTLED={}",
            khs_text(speed),
            if paused.is_some() { 1 } else { 0 },
            if zero { 1 } else { 0 },
            if throttled { 1 } else { 0 },
        ));
        if let Some(reason) = paused {
            out.push_str(&format!(";REASON={reason}"));
        }
        out.push('|');
    }
    out
}

fn help_text(writes: bool) -> String {
    let mut out = String::new();
    for name in READ_COMMANDS {
        out.push_str(name);
        out.push('\n');
    }
    if writes {
        for name in WRITE_COMMANDS {
            out.push_str(name);
            out.push('\n');
        }
    }
    out.push('|');
    out
}

fn hwinfo_text(shared: &Shared) -> String {
    let cpus = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let temp = shared
        .sensors_report()
        .cpu
        .temp_c
        .map(|temp| temp.round() as i32)
        .unwrap_or(0);
    format!(
        "OS={};NVDRIVER=;CPUS={cpus};CPUTEMP={temp};CPUFREQ=0|",
        std::env::consts::OS
    )
}

fn hold_text(shared: &Shared, param: &str, pause: bool) -> String {
    let ok = if param.is_empty() {
        shared.set_api_hold(None, pause)
    } else {
        match param.parse::<usize>() {
            Ok(index) => shared.set_api_hold(Some(index), pause),
            Err(_) => false,
        }
    };
    if ok {
        "ok|".to_string()
    } else {
        "fail|".to_string()
    }
}

fn seturl(shared: &Shared, param: &str) -> String {
    let param = log::printable_ascii(param);
    if param.is_empty() {
        return if shared.rotate() {
            "ok|".to_string()
        } else {
            "fail|".to_string()
        };
    }
    let current = shared.endpoint();
    // A URL with no scheme keeps the TLS choice of the pool it is added beside.
    // An explicit scheme, including stratum+tcp, is left as written. Passing
    // the current flag for every URL would force TLS onto stratum+tcp.
    let force_ssl = !param.contains("://") && current.ssl;
    match stratum::parse_pool_url(&param, &current.wallet, &current.password, force_ssl) {
        Ok(endpoint) => {
            if shared.append_pool(endpoint) {
                "ok|".to_string()
            } else {
                "fail|".to_string()
            }
        }
        Err(_) => "fail|".to_string(),
    }
}

fn switchpool(shared: &Shared, param: &str) -> String {
    if param.is_empty() {
        return if shared.rotate() {
            "ok|".to_string()
        } else {
            "fail|".to_string()
        };
    }
    let Ok(index) = param.parse::<usize>() else {
        return "fail|".to_string();
    };
    if shared.activate(index, true) {
        "ok|".to_string()
    } else {
        "fail|".to_string()
    }
}

/// Drop the characters that would split a control-socket record.
pub fn scrub_control_field(text: &str) -> String {
    text.chars()
        .filter(|ch| !matches!(ch, ';' | '|' | '=' | '\n' | '\r' | '\0'))
        .collect()
}

/// Pool name, URL, wallet, and job id after the record filter.
/// An empty name uses the filtered URL as the label.
pub fn control_pool_fields(name: &str, url: &str, user: &str, job: &str) -> [String; 4] {
    let name = scrub_control_field(name);
    let url = scrub_control_field(url);
    let user = scrub_control_field(user);
    let job = scrub_control_field(job);
    let label = if name.is_empty() { url.clone() } else { name };
    [label, url, user, job]
}

fn extranonce_fields(stored: &str) -> (usize, String) {
    let hex = stored
        .strip_prefix("0x")
        .or_else(|| stored.strip_prefix("0X"))
        .unwrap_or(stored);
    (hex.len() / 2, format!("0x{hex}"))
}

fn khs_text(mhs: f64) -> String {
    format!("{:.2}", mhs * 1000.0)
}

fn accmn_text(accepted: u64, uptime: u64) -> String {
    let secs = if uptime == 0 { 1 } else { uptime };
    format!("{:.3}", 60.0 * (accepted as f64) / (secs as f64))
}
