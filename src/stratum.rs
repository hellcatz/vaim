// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! One-pool Verus Stratum client.
//!
//! The session turns pool messages into a job line the solver already understands.
//! It does not open sockets. The miner loop does that.

use std::collections::HashMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::error::{Error, ErrorKind};
use crate::job::{self, Job};

fn proto(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Protocol, message)
}

fn pool_url(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Config, message)
}

const fn copy_into(buf: &mut [u8], mut at: usize, bytes: &[u8]) -> usize {
    let mut i = 0;
    while i < bytes.len() {
        buf[at] = bytes[i];
        at += 1;
        i += 1;
    }
    at
}

const VERSION: &str = env!("CARGO_PKG_VERSION");
const OS_TAG: &str = if cfg!(target_os = "linux") {
    "linux"
} else if cfg!(target_os = "windows") {
    "win"
} else if cfg!(target_os = "macos") {
    "mac"
} else {
    std::env::consts::OS
};
const ARCH_TAG: &str = if cfg!(target_arch = "x86_64") {
    "x64"
} else if cfg!(target_arch = "aarch64") {
    "arm64"
} else {
    std::env::consts::ARCH
};
const AGENT_LEN: usize = "vaim/".len() + VERSION.len() + 1 + OS_TAG.len() + 1 + ARCH_TAG.len();

const fn agent_bytes() -> [u8; AGENT_LEN] {
    let mut buf = [0u8; AGENT_LEN];
    let mut at = copy_into(&mut buf, 0, b"vaim/");
    at = copy_into(&mut buf, at, VERSION.as_bytes());
    at = copy_into(&mut buf, at, b"-");
    at = copy_into(&mut buf, at, OS_TAG.as_bytes());
    at = copy_into(&mut buf, at, b"-");
    let _ = copy_into(&mut buf, at, ARCH_TAG.as_bytes());
    buf
}

const AGENT_BYTES: [u8; AGENT_LEN] = agent_bytes();

/// `vaim/<ver>-<os>-<arch>`. Linux x86_64 is `linux-x64`, Linux aarch64 is
/// `linux-arm64`, and Windows x86_64 is `win-x64`.
pub const AGENT: &str = match std::str::from_utf8(&AGENT_BYTES) {
    Ok(text) => text,
    Err(_) => panic!("agent tag is not utf-8"),
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolEndpoint {
    pub host: String,
    pub port: u16,
    pub ssl: bool,
    pub wallet: String,
    pub password: String,
}

impl PoolEndpoint {
    pub fn url_base(&self) -> String {
        let scheme = if self.ssl {
            "stratum+ssl"
        } else {
            "stratum+tcp"
        };
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        format!("{scheme}://{host}:{}", self.port)
    }
}

/// Split `host` or `host:port`. An IPv6 address is `[address]` or
/// `[address]:port`. The host is returned without brackets.
pub fn split_host_port(hostport: &str) -> Result<(&str, Option<&str>), ()> {
    if hostport.starts_with('[') {
        let Some(end) = hostport.find(']') else {
            return Err(());
        };
        let host = &hostport[1..end];
        if host.is_empty() {
            return Err(());
        }
        let rest = &hostport[end + 1..];
        if rest.is_empty() {
            return Ok((host, None));
        }
        let Some(port) = rest.strip_prefix(':') else {
            return Err(());
        };
        if port.is_empty() {
            return Err(());
        }
        return Ok((host, Some(port)));
    }
    if hostport.chars().filter(|ch| *ch == ':').count() > 1 {
        return Err(());
    }
    match hostport.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && !port.is_empty() => Ok((host, Some(port))),
        Some(_) => Err(()),
        None if !hostport.is_empty() => Ok((hostport, None)),
        None => Err(()),
    }
}

pub fn parse_pool_url(
    input: &str,
    fallback_wallet: &str,
    fallback_password: &str,
    force_ssl: bool,
) -> Result<PoolEndpoint, Error> {
    let ssl = force_ssl || scheme_uses_tls(input);
    let rest = input
        .find("://")
        .map(|index| &input[index + 3..])
        .unwrap_or(input);
    let (userinfo, hostport) = match rest.rfind('@') {
        Some(at) => (&rest[..at], &rest[at + 1..]),
        None => ("", rest),
    };

    let mut wallet = fallback_wallet.to_string();
    let mut password = fallback_password.to_string();
    if !userinfo.is_empty() {
        if let Some(colon) = userinfo.find(':') {
            if !userinfo[..colon].is_empty() {
                wallet = userinfo[..colon].to_string();
            }
            if !userinfo[colon + 1..].is_empty() {
                password = userinfo[colon + 1..].to_string();
            }
        } else {
            wallet = userinfo.to_string();
        }
    }
    if wallet.is_empty() {
        return Err(pool_url(
            "Wallet is required; pass -u or put the wallet in the pool URL",
        ));
    }
    let (host, port_raw) = split_host_port(hostport)
        .ok()
        .and_then(|(host, port)| port.map(|port| (host, port)))
        .ok_or_else(|| {
            pool_url("Pool URL is missing the server port; use -o stratum+tcp://wallet@host:port")
        })?;
    if host.is_empty() {
        return Err(pool_url(
            "Pool URL is missing the server host; use -o stratum+tcp://wallet@host:port",
        ));
    }
    let port_raw = port_raw.split('#').next().unwrap_or(port_raw);
    let port: u16 = port_raw.parse().map_err(|_| {
        pool_url(format!(
            "Invalid server port value={port_raw}; use a number from 1 to 65535"
        ))
    })?;
    if port == 0 {
        return Err(pool_url(format!(
            "Invalid server port value={port_raw}; use a number from 1 to 65535"
        )));
    }

    Ok(PoolEndpoint {
        host: host.to_string(),
        port,
        ssl,
        wallet,
        password,
    })
}

/// TLS comes from the scheme before `://`, or from an explicit force flag.
/// `ssl://` inside the wallet or password is not a scheme.
fn scheme_uses_tls(input: &str) -> bool {
    let Some((scheme, _)) = input.split_once("://") else {
        return false;
    };
    scheme == "ssl" || scheme == "tls" || scheme.ends_with("+ssl") || scheme.ends_with("+tls")
}

#[derive(Clone, Debug)]
pub struct Notify {
    pub job_id: String,
    pub version: String,
    pub prev: String,
    pub merkle: String,
    pub sapling: String,
    pub ntime: String,
    pub nbits: String,
    pub clean: bool,
    pub solution: String,
}

#[derive(Clone, Debug)]
pub struct WorkTemplate {
    pub generation: u64,
    pub line: String,
    pub pool_solution_hex: String,
    pub job_id: String,
    pub target_hex: String,
    pub extranonce: String,
    pub clean: bool,
    /// Compact network target. The job field is the header's little-endian
    /// bytes. Zero when the field did not parse.
    pub nbits: u32,
}

#[derive(Default)]
pub struct Assembler {
    extranonce: Option<String>,
    target_pool: Option<String>,
    target_rev: Option<String>,
    notify: Option<Notify>,
    wide_target_logged: bool,
}

impl Assembler {
    pub fn set_extranonce(&mut self, hex_str: &str) -> Result<Option<WorkTemplate>, Error> {
        validate_extranonce(hex_str)?;
        let saved = self.extranonce.clone();
        self.extranonce = Some(hex_str.to_string());
        match self.publish() {
            Ok(template) => Ok(template),
            Err(err) => {
                self.extranonce = saved;
                Err(err)
            }
        }
    }

    pub fn set_target(&mut self, hex_str: &str) -> Result<Option<WorkTemplate>, Error> {
        let wide = classify_share_target(hex_str)?;
        if wide && !self.wide_target_logged {
            self.wide_target_logged = true;
            crate::log::warn("pool", "Share target matches nearly every hash");
        }
        let rev = reverse_hex_bytes(hex_str)?;
        let saved_pool = self.target_pool.clone();
        let saved_rev = self.target_rev.clone();
        self.target_pool = Some(hex_str.to_string());
        self.target_rev = Some(rev);
        match self.publish() {
            Ok(template) => Ok(template),
            Err(err) => {
                self.target_pool = saved_pool;
                self.target_rev = saved_rev;
                Err(err)
            }
        }
    }

    pub fn set_notify(&mut self, notify: Notify) -> Result<Option<WorkTemplate>, Error> {
        if !job_id_ok(&notify.job_id) {
            return Err(proto(
                "Job id is empty, longer than 31 bytes, or contains a space or a control character",
            ));
        }
        // Publish skips the header check until a target exists. A bad notify
        // saved in that gap would stay after the target update rolls back.
        self.check_notify(&notify)?;
        let saved = self.notify.clone();
        self.notify = Some(notify);
        match self.publish() {
            Ok(template) => Ok(template),
            Err(err) => {
                self.notify = saved;
                Err(err)
            }
        }
    }

    /// Reject a notify that cannot become a job. The stand-in target is only
    /// for that check; the stored target is applied later by `publish`.
    fn check_notify(&self, notify: &Notify) -> Result<(), Error> {
        let header = header_hex(notify)?;
        let extranonce = self.extranonce.clone().unwrap_or_else(|| "00".to_string());
        let target = "00".repeat(32);
        let line = format!(
            "0 1 {target} {} {header} {extranonce} {}",
            notify.job_id, notify.solution
        );
        let mut jobs = [Job::default(), Job::default(), Job::default()];
        job::parse_job_line(&line, &mut jobs)?;
        Ok(())
    }

    fn publish(&mut self) -> Result<Option<WorkTemplate>, Error> {
        let (Some(extranonce), Some(target_rev), Some(target_pool), Some(notify)) = (
            self.extranonce.clone(),
            self.target_rev.clone(),
            self.target_pool.clone(),
            self.notify.clone(),
        ) else {
            return Ok(None);
        };
        let header = header_hex(&notify)?;
        let line = format!(
            "0 1 {target_rev} {} {header} {extranonce} {}",
            notify.job_id, notify.solution
        );
        let mut jobs = [Job::default(), Job::default(), Job::default()];
        job::parse_job_line(&line, &mut jobs)?;
        let solution_hex = job::hex_encode(&jobs[1].solution[..jobs[1].solution_len]);
        // Shared::publish assigns a process-wide generation. A fresh assembler
        // on reconnect must not hand out generation 1 again.
        Ok(Some(WorkTemplate {
            generation: 0,
            line,
            pool_solution_hex: solution_hex,
            job_id: notify.job_id,
            target_hex: target_pool,
            extranonce,
            clean: notify.clean,
            nbits: parse_nbits(&notify.nbits).unwrap_or(0),
        }))
    }
}

/// Diff-1 significand on the Verus compact scale. The reference size is 27,
/// the compact form of a target whose first non-zero bytes are `0f0f0f`.
const DIFF_NUMERATOR: f64 = 0x0f0f0f as f64;
const DIFF_REF_SIZE: i32 = 0x1b;

/// Difficulty from a compact target. The high byte is the size and the low
/// 23 bits are the significand. Zero when the compact value is negative,
/// empty, or the size is outside 1..=32.
pub fn compact_difficulty(nbits: u32) -> f64 {
    let size = ((nbits >> 24) & 0xff) as i32;
    let negative = nbits & 0x0080_0000 != 0;
    let significand = (nbits & 0x007f_ffff) as f64;
    if negative || significand == 0.0 || size <= 0 || size > 32 {
        return 0.0;
    }
    let value = DIFF_NUMERATOR / significand * 256f64.powi(DIFF_REF_SIZE - size);
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Expand a compact target into 32 big-endian bytes. A negative compact
/// value, an empty significand, or a size past 32 bytes yields zeros.
pub fn expand_compact(nbits: u32) -> [u8; 32] {
    let size = ((nbits >> 24) & 0xff) as usize;
    let negative = nbits & 0x0080_0000 != 0;
    let mut word = nbits & 0x007f_ffff;
    if negative || word == 0 || size == 0 || size > 32 {
        return [0; 32];
    }
    let mut out = [0u8; 32];
    if size <= 3 {
        word >>= 8 * (3 - size);
        if size >= 1 {
            out[31] = (word & 0xff) as u8;
        }
        if size >= 2 {
            out[30] = ((word >> 8) & 0xff) as u8;
        }
        if size >= 3 {
            out[29] = ((word >> 16) & 0xff) as u8;
        }
    } else {
        let start = 32 - size;
        out[start] = ((word >> 16) & 0xff) as u8;
        if start + 1 < 32 {
            out[start + 1] = ((word >> 8) & 0xff) as u8;
        }
        if start + 2 < 32 {
            out[start + 2] = (word & 0xff) as u8;
        }
    }
    out
}

fn compact_of_be(target: &[u8; 32]) -> u32 {
    let mut start = 0usize;
    while start < 32 && target[start] == 0 {
        start += 1;
    }
    if start == 32 {
        return 0;
    }
    let mut size = 32 - start;
    let b0 = target[start] as u32;
    let b1 = if start + 1 < 32 {
        target[start + 1] as u32
    } else {
        0
    };
    let b2 = if start + 2 < 32 {
        target[start + 2] as u32
    } else {
        0
    };
    let mut significand = if size <= 3 {
        match size {
            1 => b0,
            2 => (b0 << 8) | b1,
            _ => (b0 << 16) | (b1 << 8) | b2,
        }
    } else {
        (b0 << 16) | (b1 << 8) | b2
    };
    if significand & 0x0080_0000 != 0 {
        significand >>= 8;
        size += 1;
    }
    if size > 0xff {
        return 0;
    }
    ((size as u32) << 24) | (significand & 0x007f_ffff)
}

/// Share difficulty of a big-endian pool target on the compact scale.
pub fn target_difficulty_be(target: &[u8; 32]) -> f64 {
    compact_difficulty(compact_of_be(target))
}

/// Difficulty of a share hash. `hash_le` is the digest in hasher order,
/// least significant byte first.
pub fn hash_difficulty(hash_le: &[u8; 32]) -> f64 {
    let mut be = *hash_le;
    be.reverse();
    target_difficulty_be(&be)
}

pub fn difficulty_of_target_hex(hex_str: &str) -> f64 {
    if hex_str.len() != 64 || !hex_str.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return 0.0;
    }
    let mut be = [0u8; 32];
    for index in 0..32 {
        let byte = u8::from_str_radix(&hex_str[index * 2..index * 2 + 2], 16).unwrap_or(0);
        be[index] = byte;
    }
    target_difficulty_be(&be)
}

/// The share meets network difficulty when the full digest, in big-endian
/// order, is at or under the target expanded from `nbits`. An all-zero
/// digest, or a compact value that expands to zeros, is not a block.
pub fn hash_meets_nbits(hash_le: &[u8; 32], nbits: u32) -> bool {
    if nbits == 0 || hash_le.iter().all(|byte| *byte == 0) {
        return false;
    }
    let target = expand_compact(nbits);
    if target.iter().all(|byte| *byte == 0) {
        return false;
    }
    let mut hash_be = *hash_le;
    hash_be.reverse();
    hash_be <= target
}

/// Compact target from the 8 hex digits of a Verus job. Those digits are the
/// four header bytes, little-endian, so `13141f1b` is `0x1b1f1413`.
pub fn parse_nbits(text: &str) -> Option<u32> {
    let text = text
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    if text.len() != 8 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut bytes = [0u8; 4];
    for index in 0..4 {
        bytes[index] = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(u32::from_le_bytes(bytes))
}

/// Print a difficulty without trailing zeros. Zero and non-finite values are `0`.
pub fn diff_text(value: f64) -> String {
    if !value.is_finite() || value <= 0.0 {
        return "0".to_string();
    }
    let mut text = format!("{value:.8}");
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    text
}

/// Height from a pool line shaped like `equihash <symbol> block <number>`.
pub fn height_from_text(text: &str) -> Option<u64> {
    let mut rest = text;
    while let Some(at) = rest.find("equihash ") {
        let after = &rest[at + "equihash ".len()..];
        let mut parts = after.split_whitespace();
        let symbol = parts.next()?;
        if symbol.is_empty() || parts.next() != Some("block") {
            rest = after;
            continue;
        }
        let number = parts.next()?;
        let digits: String = number
            .chars()
            .take_while(|ch| ch.is_ascii_digit())
            .collect();
        if !digits.is_empty() && number.starts_with(digits.as_str()) {
            return digits.parse().ok();
        }
        rest = after;
    }
    None
}

pub fn notify_from_params(params: &[Value], first: bool) -> Result<Notify, Error> {
    if params.len() < 8 {
        return Err(proto("Pool job is missing fields"));
    }
    let text = |index: usize, name: &str| -> Result<String, Error> {
        params[index]
            .as_str()
            .map(|value| value.to_string())
            .ok_or_else(|| proto(format!("Field {name} is not a string")))
    };
    let mut clean = params[7].as_bool().unwrap_or(false);
    if first {
        clean = true;
    }
    // Pools that omit the solution still send this one-byte placeholder.
    // Its version is 7, so the miner stops instead of inventing version 9.
    let solution = match params.get(8) {
        None | Some(Value::Null) => "07".to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(_) => return Err(proto("Solution is not a string")),
    };
    Ok(Notify {
        job_id: text(0, "job id")?,
        version: text(1, "version")?,
        prev: text(2, "previous block")?,
        merkle: text(3, "merkle root")?,
        sapling: text(4, "sapling root")?,
        ntime: text(5, "ntime")?,
        nbits: text(6, "nbits")?,
        clean,
        solution,
    })
}

fn header_hex(notify: &Notify) -> Result<String, Error> {
    let mut raw = Vec::with_capacity(108);
    for (name, field, size) in [
        ("version", notify.version.as_str(), 4usize),
        ("previous block", notify.prev.as_str(), 32),
        ("merkle root", notify.merkle.as_str(), 32),
        ("sapling root", notify.sapling.as_str(), 32),
        ("ntime", notify.ntime.as_str(), 4),
        ("nbits", notify.nbits.as_str(), 4),
    ] {
        let bytes = decode_hex(name, field)?;
        if bytes.len() != size {
            return Err(proto(format!(
                "Field {name} must be {size} bytes, got {}",
                bytes.len()
            )));
        }
        raw.extend(bytes);
    }
    Ok(job::hex_encode(&raw))
}

/// True when the reversed target's high byte is 0xff, so nearly every hash is a share.
/// The target is still accepted. Low-difficulty pools are legitimate.
pub fn classify_share_target(hex_str: &str) -> Result<bool, Error> {
    if hex_str.len() != 64 {
        return Err(proto(format!(
            "Share target must be 64 hex characters, got {}",
            hex_str.len()
        )));
    }
    let rev = reverse_hex_bytes(hex_str)?;
    Ok(share_target_nearly_all(&rev))
}

fn share_target_nearly_all(reversed_hex: &str) -> bool {
    let bytes = reversed_hex.as_bytes();
    bytes.len() >= 2
        && bytes[bytes.len() - 2].eq_ignore_ascii_case(&b'f')
        && bytes[bytes.len() - 1].eq_ignore_ascii_case(&b'f')
}

fn reverse_hex_bytes(hex_str: &str) -> Result<String, Error> {
    let mut bytes = decode_hex("share target", hex_str)?;
    bytes.reverse();
    Ok(job::hex_encode(&bytes))
}

/// The tail holds the pool nonce and a 4-byte counter. Longer than 11 bytes,
/// empty, or non-hex disables the pool instead of keeping a bad job.
fn validate_extranonce(hex_str: &str) -> Result<(), Error> {
    let bytes = match decode_hex("extra nonce", hex_str) {
        Ok(bytes) => bytes,
        Err(err) => {
            return Err(incompatible_nonce(format!(
                "Pool is not compatible extra nonce is invalid; {err}"
            )));
        }
    };
    if bytes.is_empty() || bytes.len() > job::MAX_EXTRANONCE_BYTES {
        return Err(incompatible_nonce(format!(
            "Pool is not compatible extra nonce is {} bytes; the limit is {} ({} - {})",
            bytes.len(),
            job::MAX_EXTRANONCE_BYTES,
            job::TAIL_LEN,
            job::COUNTER_BYTES,
        )));
    }
    Ok(())
}

fn incompatible_nonce(message: impl Into<String>) -> Error {
    Error::protocol(message)
}

/// A job is clean on the first previous-block hash, when those bytes change,
/// and when the hex does not decode. The same decoded bytes are not clean.
pub fn clean_from_prevhash(previous: Option<&[u8]>, prev_hex: &str) -> bool {
    let Ok(next) = decode_hex("previous block", prev_hex) else {
        return true;
    };
    !matches!(previous, Some(prev) if prev == next.as_slice())
}

pub fn decode_hex(name: &str, hex_str: &str) -> Result<Vec<u8>, Error> {
    if !hex_str.len().is_multiple_of(2) {
        return Err(proto(format!("Field {name} has an odd hex length")));
    }
    if !hex_str.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(proto(format!("Field {name} is not hex")));
    }
    let bytes = hex_str.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut index = 0;
    while index < bytes.len() {
        let hi = hex_val(bytes[index]);
        let lo = hex_val(bytes[index + 1]);
        out.push((hi << 4) | lo);
        index += 2;
    }
    Ok(out)
}

fn hex_val(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        b'A'..=b'F' => byte - b'A' + 10,
        _ => 0,
    }
}

/// Longest `client.reconnect` wait. A larger pool value is clamped.
pub const MAX_RECONNECT_WAIT: u64 = 300;

/// One `client.reconnect` target. `None` keeps the host or port already in use.
pub struct Reconnect {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub wait_secs: u64,
}

pub enum Effect {
    Send(String),
    Extranonce(String),
    Target(String),
    Notify(Notify),
    Disconnect,
    /// `Err` is a malformed target. The miner reconnects to the configured pool.
    Reconnect(Result<Reconnect, Error>),
    Accepted {
        id: u64,
        latency_ms: i64,
    },
    Rejected {
        id: u64,
        latency_ms: i64,
        reason: String,
    },
    /// `None` clears the active connection's stored session id.
    SessionId(Option<String>),
    Xnsub(bool),
    Message(String),
    Info(String),
    Warn(String),
    Error(String),
}

pub enum SubmitOut {
    Send {
        line: String,
        note: Option<String>,
        id: u64,
    },
    TimedOut,
    /// The request id counter cannot advance. The session must stop.
    Stopped(String),
}

pub struct Session {
    next_id: u64,
    methods: HashMap<u64, String>,
    submit_sent_at: HashMap<u64, Instant>,
    wallet: String,
    password: String,
    have_job: bool,
    /// Send `mining.extranonce.subscribe` after the pool accepts the wallet.
    subscribe_extranonce: bool,
    /// The parameter form was rejected once. The next subscribe uses `[]`.
    bare_subscribe: bool,
}

impl Session {
    pub fn with_extranonce(wallet: &str, password: &str, subscribe_extranonce: bool) -> Self {
        Self {
            next_id: 1,
            methods: HashMap::new(),
            submit_sent_at: HashMap::new(),
            wallet: wallet.to_string(),
            password: password.to_string(),
            have_job: false,
            subscribe_extranonce,
            bare_subscribe: false,
        }
    }

    /// `resume` is the session id from the previous subscribe on this pool.
    /// The first connection, and a pool that omitted one, send null.
    pub fn start(&mut self, resume: Option<&str>) -> Effect {
        let session = match resume {
            Some(id) if !id.is_empty() => Value::String(id.to_string()),
            _ => Value::Null,
        };
        self.request("mining.subscribe", json!([AGENT, session]))
    }

    pub fn submit(&mut self, job_id: &str, ntime: &str, extra: &str, solution: &str) -> SubmitOut {
        if let Some(oldest) = self.submit_sent_at.values().copied().min() {
            if oldest.elapsed() > Duration::from_secs(5) {
                return SubmitOut::TimedOut;
            }
        }
        let note = if self.submit_sent_at.is_empty() {
            None
        } else {
            Some("submitting another share before receiving response from previous".to_string())
        };
        let (id, line) = match self.request_line(
            "mining.submit",
            json!([self.wallet, job_id, ntime, extra, solution]),
        ) {
            Ok(sent) => sent,
            Err(err) => return SubmitOut::Stopped(err.to_string()),
        };
        self.submit_sent_at.insert(id, Instant::now());
        SubmitOut::Send { line, note, id }
    }

    pub fn keepalive(&mut self, ping: bool) -> Effect {
        if ping {
            self.request("mining.ping", json!([]))
        } else {
            self.request("keepalived", json!([]))
        }
    }

    pub fn handle_line(&mut self, line: &str, hashrate_mhs: f64) -> Vec<Effect> {
        let value: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(err) => {
                return vec![Effect::Warn(format!(
                    "Ignored a malformed pool message: {}",
                    crate::log::pool_field(&err.to_string())
                ))];
            }
        };
        let Some(object) = value.as_object() else {
            return vec![Effect::Warn(
                "Ignored a pool message that is not an object".into(),
            )];
        };
        // A method is a notification or a request, whatever else it carries.
        // An error object with no method is still the reply to a submit.
        // Leaving it pending credits the next accept to the wrong share.
        if object.contains_key("method") {
            self.handle_method(object, hashrate_mhs)
        } else if object.contains_key("result") || object.contains_key("error") {
            self.handle_result(object)
        } else {
            vec![Effect::Warn(
                "Ignored a pool message with no method or result".into(),
            )]
        }
    }

    fn handle_result(&mut self, object: &Map<String, Value>) -> Vec<Effect> {
        let Some(id) = object.get("id").and_then(json_id) else {
            return vec![Effect::Warn("Pool result is missing an id".into())];
        };
        let Some(method) = self.methods.remove(&id) else {
            return vec![Effect::Warn(format!("Unknown pool response id={id}"))];
        };
        let result = object.get("result").cloned().unwrap_or(Value::Null);
        match method.as_str() {
            "mining.submit" => {
                let latency_ms = self.take_latency(id);
                if !reply_has_error(object) && json_truthy(&result) {
                    vec![Effect::Accepted { id, latency_ms }]
                } else {
                    let reason = object
                        .get("error")
                        .map(|value| value.to_string())
                        .unwrap_or_else(|| "rejected".to_string());
                    vec![Effect::Rejected {
                        id,
                        latency_ms,
                        reason,
                    }]
                }
            }
            "mining.subscribe" => self.finish_subscribe(object, &result),
            "mining.authorize" => {
                if reply_has_error(object) || !json_truthy(&result) {
                    return vec![
                        Effect::Error(format!(
                            "Pool rejected the miner wallet={}; check the wallet and password",
                            self.wallet
                        )),
                        Effect::Disconnect,
                    ];
                }
                let who = object
                    .get("address")
                    .and_then(Value::as_str)
                    .unwrap_or(self.wallet.as_str());
                let mut effects = vec![Effect::Info(format!(
                    "Pool authorized miner wallet={}",
                    crate::log::pool_field(who)
                ))];
                if self.subscribe_extranonce {
                    effects.push(self.request("mining.extranonce.subscribe", json!([])));
                }
                effects
            }
            "mining.extranonce.subscribe" => {
                let accepted = !reply_has_error(object) && json_truthy(&result);
                if accepted {
                    vec![
                        Effect::Xnsub(true),
                        Effect::Info("Accepted extra nonce subscription".into()),
                    ]
                } else {
                    vec![
                        Effect::Xnsub(false),
                        Effect::Warn("Pool declined the extra nonce subscription".into()),
                    ]
                }
            }
            "mining.ping" | "keepalived" => Vec::new(),
            other => vec![Effect::Warn(format!(
                "Unhandled pool response method={other}"
            ))],
        }
    }

    fn handle_method(&mut self, object: &Map<String, Value>, hashrate_mhs: f64) -> Vec<Effect> {
        let method = object.get("method").and_then(Value::as_str).unwrap_or("");
        let params = object
            .get("params")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let id = object.get("id").cloned().unwrap_or(Value::Null);
        match method {
            "mining.set_target" => match params.first().and_then(Value::as_str) {
                Some(target) => vec![Effect::Target(target.to_string())],
                None => vec![Effect::Warn("Set target is missing the target".into())],
            },
            "mining.set_extranonce" => match params.first().and_then(Value::as_str) {
                Some(extra) => vec![Effect::Extranonce(extra.to_string())],
                None => vec![Effect::Warn("Set extranonce is missing the nonce".into())],
            },
            "mining.notify" => match notify_from_params(&params, !self.have_job) {
                Ok(notify) => {
                    self.have_job = true;
                    vec![Effect::Notify(notify)]
                }
                Err(err) => vec![Effect::Warn(format!("Ignored job: {err}"))],
            },
            "client.reconnect" => {
                vec![Effect::Reconnect(parse_reconnect(object.get("params")))]
            }
            "client.get_algo" => vec![self.respond(id, json!("verus"))],
            "client.get_version" => vec![self.respond(id, json!(AGENT))],
            "client.get_stats" => vec![self.respond(
                id,
                json!({
                    "algo": "verus",
                    "type": "cpu",
                    "device": "CPU",
                    "mhs": hashrate_mhs,
                    "client": AGENT,
                    "os": os_name(),
                }),
            )],
            "client.show_message" => {
                let raw = params.first().and_then(Value::as_str).unwrap_or("");
                let mut effects = Vec::new();
                if let Some(text) = show_message_text(raw) {
                    effects.push(Effect::Message(text));
                }
                effects.push(self.respond(id, json!(true)));
                effects
            }
            "mining.ping" => vec![self.respond(id, json!(true))],
            "mining.pong" | "keepalived" => Vec::new(),
            other => vec![Effect::Warn(format!(
                "Unsupported pool method name={}",
                crate::log::pool_field(other)
            ))],
        }
    }

    fn finish_subscribe(&mut self, object: &Map<String, Value>, result: &Value) -> Vec<Effect> {
        if reply_has_error(object) {
            return self.subscribe_fallback();
        }
        let Some(extra) = result
            .as_array()
            .and_then(|items| items.get(1))
            .and_then(Value::as_str)
        else {
            return vec![Effect::Warn("Subscribe result has no extra nonce".into())];
        };
        let mut effects = vec![Effect::SessionId(session_id_from_subscribe(result))];
        effects.push(Effect::Extranonce(extra.to_string()));
        effects.push(self.request("mining.authorize", json!([self.wallet, self.password])));
        effects
    }

    /// One retry with `[]` after `[agent, session]` is rejected. A second
    /// error is the failed subscribe.
    fn subscribe_fallback(&mut self) -> Vec<Effect> {
        if self.bare_subscribe {
            return vec![Effect::Warn("Subscribe result has no extra nonce".into())];
        }
        self.bare_subscribe = true;
        vec![
            Effect::SessionId(None),
            self.request("mining.subscribe", json!([])),
        ]
    }

    fn request(&mut self, method: &str, params: Value) -> Effect {
        match self.request_line(method, params) {
            Ok((_id, line)) => Effect::Send(line),
            Err(err) => Effect::Error(err.to_string()),
        }
    }

    fn alloc_id(&mut self) -> Result<u64, Error> {
        let id = self.next_id;
        if self.methods.contains_key(&id) {
            return Err(proto(format!(
                "Stratum request id is still in use id={id}; disconnecting so the pool can be tried again"
            )));
        }
        self.next_id = self.next_id.checked_add(1).ok_or_else(|| {
            proto(
                "Stratum request id counter would wrap; disconnecting so the pool can be tried again",
            )
        })?;
        Ok(id)
    }

    fn request_line(&mut self, method: &str, params: Value) -> Result<(u64, String), Error> {
        let id = self.alloc_id()?;
        self.methods.insert(id, method.to_string());
        let line = serde_json::to_string(&json!({
            "id": id,
            "method": method,
            "params": params,
        }))
        .unwrap_or_else(|_| "{}".to_string());
        Ok((id, line))
    }

    fn respond(&self, id: Value, result: Value) -> Effect {
        let line = serde_json::to_string(&json!({
            "id": id,
            "result": result,
        }))
        .unwrap_or_else(|_| "{}".to_string());
        Effect::Send(line)
    }

    fn take_latency(&mut self, id: u64) -> i64 {
        match self.submit_sent_at.remove(&id) {
            Some(sent) => sent.elapsed().as_millis() as i64,
            None => -1,
        }
    }
}

/// Missing, null, and false mean the pool reported no error.
/// Any other value is an error, including 0 and "0".
fn reply_has_error(object: &Map<String, Value>) -> bool {
    match object.get("error") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(_) => true,
    }
}

/// Session id from `result[0]`. `mining.notify` wins when several pairs are
/// present. A null, empty, or non-string value is ignored.
fn session_id_from_subscribe(result: &Value) -> Option<String> {
    let items = result.as_array()?;
    session_id_value(items.first()?)
}

fn session_id_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => nonempty(text),
        Value::Array(items) => session_id_list(items),
        _ => None,
    }
}

fn session_id_list(items: &[Value]) -> Option<String> {
    if items.first().and_then(Value::as_str).is_some() {
        return pair_second(items);
    }
    for item in items {
        let Value::Array(pair) = item else {
            continue;
        };
        if pair.first().and_then(Value::as_str) == Some("mining.notify") {
            if let Some(id) = pair_second(pair) {
                return Some(id);
            }
        }
    }
    for item in items {
        let Value::Array(pair) = item else {
            continue;
        };
        return pair_second(pair);
    }
    None
}

fn pair_second(pair: &[Value]) -> Option<String> {
    pair.get(1).and_then(Value::as_str).and_then(nonempty)
}

fn nonempty(text: &str) -> Option<String> {
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

fn json_id(value: &Value) -> Option<u64> {
    if let Some(id) = value.as_u64() {
        return Some(id);
    }
    if let Some(id) = value.as_i64() {
        if id >= 0 {
            return Some(id as u64);
        }
    }
    value.as_str().and_then(|text| text.parse().ok())
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|value| value != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

pub fn os_name() -> &'static str {
    match std::env::consts::OS {
        "linux" => "Linux",
        "windows" => "Windows",
        "macos" => "Darwin",
        other => other,
    }
}

/// `client.reconnect` params are `[hostname, port, waittime]`.
/// A missing list, null, or empty host and port keep the current endpoint.
pub fn parse_reconnect(params: Option<&Value>) -> Result<Reconnect, Error> {
    let Some(params) = params else {
        return Ok(empty_reconnect());
    };
    if params.is_null() {
        return Ok(empty_reconnect());
    }
    let Some(items) = params.as_array() else {
        return Err(proto("reconnect params are not a list"));
    };
    let host = match items.first() {
        None => None,
        Some(value) => parse_reconnect_host(value)?,
    };
    let port = match items.get(1) {
        None => None,
        Some(value) => parse_reconnect_port(value)?,
    };
    let wait_secs = match items.get(2) {
        None => 0,
        Some(value) => parse_reconnect_wait(value)?,
    };
    Ok(Reconnect {
        host,
        port,
        wait_secs,
    })
}

fn empty_reconnect() -> Reconnect {
    Reconnect {
        host: None,
        port: None,
        wait_secs: 0,
    }
}

fn parse_reconnect_host(value: &Value) -> Result<Option<String>, Error> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) if text.is_empty() => Ok(None),
        Value::String(text) if reconnect_host_ok(text) => Ok(Some(text.clone())),
        _ => Err(proto("reconnect hostname is invalid")),
    }
}

fn parse_reconnect_port(value: &Value) -> Result<Option<u16>, Error> {
    let parsed = match value {
        Value::Null => return Ok(None),
        Value::String(text) if text.is_empty() => return Ok(None),
        Value::String(text) => {
            if !text.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(proto("reconnect port is invalid"));
            }
            text.parse::<u64>()
                .map_err(|_| proto("reconnect port is invalid"))?
        }
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| proto("reconnect port is invalid"))?,
        _ => return Err(proto("reconnect port is invalid")),
    };
    if parsed == 0 {
        return Ok(None);
    }
    if parsed > u64::from(u16::MAX) {
        return Err(proto("reconnect port is invalid"));
    }
    Ok(Some(parsed as u16))
}

fn parse_reconnect_wait(value: &Value) -> Result<u64, Error> {
    let parsed = match value {
        Value::Null => return Ok(0),
        Value::String(text) if text.is_empty() => return Ok(0),
        Value::String(text) => {
            if !text.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(proto("reconnect wait is invalid"));
            }
            text.parse::<u64>()
                .map_err(|_| proto("reconnect wait is invalid"))?
        }
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| proto("reconnect wait is invalid"))?,
        _ => return Err(proto("reconnect wait is invalid")),
    };
    Ok(parsed.min(MAX_RECONNECT_WAIT))
}

/// Redirects followed on one connection before the miner stays on the current host.
pub const REDIRECT_HOP_CAP: u8 = 3;

/// Loopback, private, link-local, or unspecified, including an IPv4-mapped form.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalRange {
    Loopback,
    Private,
    LinkLocal,
    Unspecified,
}

fn local_range(addr: IpAddr) -> Option<LocalRange> {
    let mapped = match addr {
        IpAddr::V4(v4) => Some(v4),
        IpAddr::V6(v6) => v6.to_ipv4_mapped(),
    };
    if let Some(v4) = mapped {
        if v4.is_loopback() {
            return Some(LocalRange::Loopback);
        }
        if v4.is_unspecified() {
            return Some(LocalRange::Unspecified);
        }
        if v4.is_private() {
            return Some(LocalRange::Private);
        }
        if v4.is_link_local() {
            return Some(LocalRange::LinkLocal);
        }
        return None;
    }
    let IpAddr::V6(v6) = addr else {
        return None;
    };
    if v6.is_loopback() {
        return Some(LocalRange::Loopback);
    }
    if v6.is_unspecified() {
        return Some(LocalRange::Unspecified);
    }
    let first = v6.segments()[0];
    if first & 0xfe00 == 0xfc00 {
        return Some(LocalRange::Private);
    }
    if first & 0xffc0 == 0xfe80 {
        return Some(LocalRange::LinkLocal);
    }
    None
}

/// A trusted reconnect may use `next` when it is a global address, or when
/// `current` already has an address of that same local kind. An empty
/// `current` allows only a global address.
pub fn redirect_address_allowed(current: &[IpAddr], next: IpAddr) -> bool {
    match local_range(next) {
        None => true,
        Some(kind) => current.iter().any(|addr| local_range(*addr) == Some(kind)),
    }
}

fn reconnect_host_ok(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 || !host.is_ascii() {
        return false;
    }
    if host
        .bytes()
        .any(|byte| byte.is_ascii_whitespace() || byte < 0x20 || byte == 0x7f)
    {
        return false;
    }
    if host.contains("://") {
        return false;
    }
    if host
        .bytes()
        .any(|byte| matches!(byte, b'/' | b'\\' | b'@' | b'?' | b'#' | b'%' | b'[' | b']'))
    {
        return false;
    }
    if host.contains(':') {
        return host.parse::<std::net::Ipv6Addr>().is_ok();
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() == 4
        && labels
            .iter()
            .all(|label| label.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return host.parse::<std::net::Ipv4Addr>().is_ok();
    }
    labels.iter().all(|label| dns_label_ok(label))
}

const MAX_SHOW_MESSAGE: usize = 512;

/// Printable ASCII for a pool `client.show_message` line.
/// Escape sequences are removed first so a payload such as `[31m` is not kept.
/// Empty text is omitted. A longer line is cut to 512 bytes and ends with `...`.
fn show_message_text(raw: &str) -> Option<String> {
    let stripped = strip_show_escapes(raw);
    let mut out = String::new();
    let mut spaced = false;
    for ch in stripped.chars() {
        if matches!(ch, ' ' | '\t' | '\n' | '\r') {
            spaced = true;
            continue;
        }
        if !ch.is_ascii_graphic() {
            continue;
        }
        if spaced && !out.is_empty() {
            out.push(' ');
        }
        spaced = false;
        out.push(ch);
    }
    if out.is_empty() {
        return None;
    }
    Some(cap_show_message(&out))
}

fn cap_show_message(text: &str) -> String {
    if text.len() <= MAX_SHOW_MESSAGE {
        return text.to_string();
    }
    let mut end = MAX_SHOW_MESSAGE - 3;
    while end > 0 && text.as_bytes()[end - 1] == b' ' {
        end -= 1;
    }
    let mut out = String::with_capacity(end + 3);
    out.push_str(&text[..end]);
    out.push_str("...");
    out
}

fn strip_show_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' || ch == '\u{9b}' || ch == '\u{9d}' {
            crate::log::skip_escape(&mut chars, ch);
            continue;
        }
        out.push(ch);
    }
    out
}

/// A job id is one token in the work line. A space, break, or other control
/// would split that line or look like another log record.
fn job_id_ok(id: &str) -> bool {
    !id.is_empty() && id.len() <= 31 && !id.chars().any(|ch| ch.is_whitespace() || ch.is_control())
}

fn dns_label_ok(label: &str) -> bool {
    let bytes = label.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    if bytes.first() == Some(&b'-') || bytes.last() == Some(&b'-') {
        return false;
    }
    bytes
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'-')
}
