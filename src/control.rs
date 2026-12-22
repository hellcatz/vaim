// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! ccminer text control socket.
//!
//! One command per connection. The reply is `key=value` records and a trailing
//! NUL. An unknown command closes with no body. There is no password. The
//! socket is off unless a bind names an address. A non-loopback address needs
//! an allow list. An empty allow list accepts every peer that can connect.
//! `127.0.0.1` on the list allows any local user. `W:` and a bare address may
//! quit, seturl, switchpool, pause, and resume.
//! `R:` may read. A peer that is not on the list gets no reply. A taken port
//! stays down.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::log;
use crate::state::{Shared, Snapshot};
use crate::stratum;

/// A line longer than this is dropped. It is not run as a command.
const MAX_LINE: usize = 8192;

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

pub fn parse_bind(value: &str) -> Result<Option<Bind>, String> {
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

fn bind_error(value: &str) -> String {
    log::fail(
        "config",
        format!(
            "Invalid command bind value={value}; use a port such as 4068 or an address such as 127.0.0.1:4068"
        ),
    )
}

pub fn parse_allow(value: &str) -> Result<Vec<WriteAllow>, String> {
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

fn parse_allow_spec(spec: &str, entry: &str, write: bool) -> Result<WriteAllow, String> {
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

fn allow_error(value: &str) -> String {
    log::fail(
        "config",
        format!(
            "Allow entry value={value} is not an address; use ip, ip/prefix, W:ip, R:ip, or 0/0"
        ),
    )
}

/// An empty list accepts every peer. A list accepts only the named IPv4 hosts.
pub fn connection_allowed(peer: IpAddr, allow: &[WriteAllow]) -> bool {
    if allow.is_empty() {
        return true;
    }
    match peer {
        IpAddr::V4(ip) => allow.iter().any(|entry| entry.matches(ip)),
        IpAddr::V6(_) => false,
    }
}

/// An empty list may change the miner. On a list, only `W:` and a bare address may.
pub fn writes_allowed(peer: IpAddr, allow: &[WriteAllow]) -> bool {
    if allow.is_empty() {
        return true;
    }
    match peer {
        IpAddr::V4(ip) => allow.iter().any(|entry| entry.write && entry.matches(ip)),
        IpAddr::V6(_) => false,
    }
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
    loop {
        if shared.shutdown.load(Ordering::Relaxed) {
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => handle_client(stream, &shared, allow),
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
        Err(_) if allow.is_empty() => true,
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
        "sensors" => Some(crate::telemetry::sensors_payload(&shared.sensors_report())),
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
        diff_text(diff),
        diff_text(best),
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
    let url = &pool.url;
    let label = pool_label(&pool.name, url);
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
        "POOL={label};ALGO=verus;URL={url};USER={};SOLV={};ACC={};REJ={};STALE={};H={};\
         JOB={};DIFF={};BEST={};N2SZ={n2sz};N2={n2};PING={ping};DISCO={disco};WAIT={};\
         UPTIME={uptime};LAST={last}|",
        pool.wallet,
        pool.solved,
        pool.accepted,
        pool.rejected,
        pool.stale,
        pool.height,
        pool.job_id,
        diff_text(pool.share_diff),
        diff_text(pool.best),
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
    let cpus = std::thread::available_parallelism()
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
    if param.is_empty() {
        return if shared.rotate() {
            "ok|".to_string()
        } else {
            "fail|".to_string()
        };
    }
    let current = shared.endpoint();
    match stratum::parse_pool_url(param, &current.wallet, &current.password, false) {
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

fn pool_label(name: &str, url: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|ch| !matches!(ch, ';' | '|' | '=' | '\n' | '\r' | '\0'))
        .collect();
    if cleaned.is_empty() {
        url.to_string()
    } else {
        cleaned
    }
}

fn diff_text(value: f64) -> String {
    stratum::diff_text(value)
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
