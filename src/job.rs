// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Job line parser and the nonce template the solver writes into a block.
//!
//! A job line is `paused pool_id target job_id header extranonce solution`.

use crate::error::{Error, ErrorKind};

pub const HEADER_LEN: usize = 140;
pub const SOLUTION_LEN: usize = 1344;
pub const BLOCK_SIZE: usize = 1487;
pub const NONCE_OFFSET: usize = 108;
pub const NTIME_OFFSET: usize = 100;
pub const NBITS_OFFSET: usize = 104;
/// Counters in one 24-bit slice. A nonzero solver cpu keeps this slice under
/// that high byte. One worker on cpu 0, and every multi-worker span, uses a
/// wider window instead (`counter_span`).
pub const MAX_HASHES: u64 = 0x00ff_ffff;
/// Four bytes immediately before the 15-byte tail. Changing it changes the key.
pub const GRIND_AT: usize = SOLUTION_LEN - 19;
/// Last 15 bytes of the solution. They land in the carryless-multiply buffer
/// and do not change the key.
pub const TAIL_LEN: usize = 15;
pub const TAIL_AT: usize = SOLUTION_LEN - TAIL_LEN;
/// The miner writes this many counter bytes after the pool nonce.
pub const COUNTER_BYTES: usize = 4;
/// Longest pool nonce that still leaves the counter inside the tail.
pub const MAX_EXTRANONCE_BYTES: usize = TAIL_LEN - COUNTER_BYTES;
/// Header, solution marker, and solution bytes up to the grind word.
/// Those bytes pick the key. The grind word and the tail do not.
pub const KEY_PREFIX_LEN: usize = HEADER_LEN + 3 + GRIND_AT;
const MAX_POOLS: usize = 3;
const SOL_MARKER: [u8; 3] = [0xfd, 0x40, 0x05];

#[derive(Clone)]
pub struct Job {
    pub active: bool,
    pub update_required: bool,
    pub pre_cleared: bool,
    pub merged: bool,
    pub fixed_nonce_bytes: usize,
    pub pool_char: u8,
    pub pool_index: u8,
    pub target: [u8; 32],
    pub job_id: String,
    pub header: [u8; HEADER_LEN],
    pub solution: [u8; SOLUTION_LEN],
    pub solution_len: usize,
    pub nonce: [u8; 32],
    pub hashes: u64,
    /// Next counter inside this worker's span. See `counter_span`.
    pub offset: u64,
    /// Word before the tail. It advances when this worker's counter span is used up.
    pub grind: u32,
    /// Seven tail bytes. They stay zero.
    pub lock: [u8; 7],
    /// Little-endian solution version from the pool. Below 9 the pool is
    /// refused. 9 and newer are hashed and submitted as sent. The algorithm
    /// stays VerusHash 2.3.
    pub solution_version: u32,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            active: false,
            update_required: false,
            pre_cleared: false,
            merged: false,
            fixed_nonce_bytes: 4,
            pool_char: 0,
            pool_index: 0,
            target: [0; 32],
            job_id: String::new(),
            header: [0; HEADER_LEN],
            solution: [0; SOLUTION_LEN],
            solution_len: 0,
            nonce: [0; 32],
            hashes: 0,
            offset: 0,
            grind: 0,
            lock: [0; 7],
            solution_version: 0,
        }
    }
}

pub fn parse_job_line(line: &str, jobs: &mut [Job; MAX_POOLS]) -> Result<bool, Error> {
    let line = line.trim_end_matches('\r');
    let bytes = line.as_bytes();
    let mut cur = Cursor { s: bytes, i: 0 };

    let paused_ch = cur.take_field_byte();
    cur.expect_space()?;
    let pool_char = cur.take_field_byte();
    cur.expect_space()?;
    let pool_index = if pool_char >= b'0' {
        pool_char - b'0'
    } else {
        pool_char
    };
    if pool_index as usize >= MAX_POOLS {
        return Err(bad_job(format!(
            "Pool id {pool_index} is outside 0..{MAX_POOLS}"
        )));
    }

    let job = &mut jobs[pool_index as usize];
    // A failed line must not keep the previous job active with new bytes.
    job.active = false;
    job.pool_char = pool_char;
    job.pool_index = pool_index;

    // A short target used to leave the previous job's tail in place.
    // Padding the rest with zeros would also make shares easier.
    job.target = [0; 32];
    let mut target_n = 0;
    while target_n < 32 && cur.peek().is_some() && cur.peek() != Some(b' ') {
        job.target[target_n] = cur.hex_byte()?;
        target_n += 1;
    }
    if target_n != 32 {
        return Err(bad_job("Share target must be 32 bytes"));
    }
    cur.expect_space()?;

    let id_start = cur.i;
    while cur.peek().is_some() && cur.peek() != Some(b' ') && cur.i - id_start < 31 {
        cur.i += 1;
    }
    if cur.peek() != Some(b' ') {
        return Err(bad_job(
            "Job id is missing a terminator or is longer than 31 bytes",
        ));
    }
    job.job_id = String::from_utf8_lossy(&cur.s[id_start..cur.i]).into_owned();
    cur.i += 1;

    let mut header_n = 0;
    while header_n < HEADER_LEN && cur.peek().is_some() && cur.peek() != Some(b' ') {
        job.header[header_n] = cur.hex_byte()?;
        header_n += 1;
    }
    cur.expect_space()?;

    job.fixed_nonce_bytes = 0;
    job.nonce = [0; 32];
    while header_n < HEADER_LEN && cur.peek().is_some() && cur.peek() != Some(b' ') {
        let byte = cur.hex_byte()?;
        job.header[header_n] = byte;
        if job.fixed_nonce_bytes < job.nonce.len() {
            job.nonce[job.fixed_nonce_bytes] = byte;
        }
        job.fixed_nonce_bytes += 1;
        header_n += 1;
    }
    if job.fixed_nonce_bytes == 0 || job.fixed_nonce_bytes > MAX_EXTRANONCE_BYTES {
        return Err(bad_job(format!(
            "Fixed nonce is {} bytes; the solver accepts 1 to {} ({} - {})",
            job.fixed_nonce_bytes, MAX_EXTRANONCE_BYTES, TAIL_LEN, COUNTER_BYTES
        )));
    }
    cur.expect_space()?;

    // The solution is the rest of the line. A space or a non-hex byte used to
    // be left unread, and splice_solution then panicked on that tail.
    let field = std::str::from_utf8(&cur.s[cur.i..])
        .map_err(|_| bad_job("Solution must be even-length hex"))?;
    let raw = decode_solution_field(field)?;
    job.solution = [0; SOLUTION_LEN];
    job.solution[..raw.len()].copy_from_slice(&raw);
    let solution_n = raw.len();
    job.solution_len = solution_n;
    job.grind = 0;
    job.lock = [0; 7];
    job.offset = 0;
    job.solution_version = u32::from_le_bytes([
        job.solution[0],
        job.solution[1],
        job.solution[2],
        job.solution[3],
    ]);
    let sol_ver = job.solution_version;
    if sol_ver < MIN_SOLUTION_VERSION {
        return Err(Error::protocol(format!(
            "Pool is not compatible solution_version={sol_ver} minimum={MIN_SOLUTION_VERSION}"
        )));
    }
    job.merged = false;
    job.pre_cleared = false;
    if sol_ver > 6 && job.solution[5] > 0 {
        job.merged = true;
        let mut pre = [0u8; 196];
        pre[0..32].copy_from_slice(&job.header[4..36]);
        pre[32..64].copy_from_slice(&job.header[36..68]);
        pre[64..96].copy_from_slice(&job.header[68..100]);
        pre[128..132].copy_from_slice(&job.header[NBITS_OFFSET..NBITS_OFFSET + 4]);
        pre[132..196].copy_from_slice(&job.solution[8..72]);
        job.pre_cleared = pre.iter().all(|byte| *byte == 0);
    }

    job.active = job.header.iter().any(|byte| *byte != 0);
    job.update_required = true;
    Ok(paused_ch > b'0')
}

/// Lowest solution version this miner will hash. Newer versions stay as the
/// pool sent them. The VerusHash 2.3 algorithm does not follow that number.
pub const MIN_SOLUTION_VERSION: u32 = 9;

/// True when `err` says the pool solution version is below the minimum.
pub fn is_incompatible_pool(err: &Error) -> bool {
    err.message().starts_with("Pool is not compatible")
}

fn bad_job(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Protocol, message)
}

/// Offset of the 4-byte counter inside the 15-byte tail.
/// A pool nonce of `MAX_EXTRANONCE_BYTES` leaves the counter in the last 4 bytes.
pub fn counter_tail_offset(job: &Job) -> usize {
    if job.fixed_nonce_bytes <= COUNTER_BYTES {
        COUNTER_BYTES
    } else {
        job.fixed_nonce_bytes
    }
}

/// Same counter, as an index into the 64-byte hash buffer.
pub fn counter_buf_offset(job: &Job) -> usize {
    32 + counter_tail_offset(job)
}

/// Nonces one CPU keeps when a GPU worker is in the same process.
///
/// Each CPU keeps this many counters and the GPUs share the rest of the
/// 32-bit counter. Many CPUs still leave the GPUs at least half of that counter.
const CPU_SLICE: u64 = 1 << 28;

struct Placement {
    span: u64,
    origin: u64,
}

fn placement(cpu: u32, workers: u32, gpus: u32) -> Placement {
    let workers = workers.max(1);
    let gpus = gpus.min(workers);
    let space = 1u64 << 32;
    if workers == 1 {
        if cpu == 0 {
            return Placement {
                span: space,
                origin: 0,
            };
        }
        return Placement {
            span: MAX_HASHES,
            origin: u64::from(cpu & 0xff) << 24,
        };
    }
    let cpus = workers - gpus;
    if gpus == 0 || cpus == 0 {
        let span = space / u64::from(workers);
        return Placement {
            span,
            origin: u64::from(cpu) * span,
        };
    }
    let cpu_cap = (space / 2) / u64::from(cpus);
    let cpu_slice = if cpu_cap == 0 {
        0
    } else if CPU_SLICE > cpu_cap {
        cpu_cap
    } else {
        CPU_SLICE
    };
    if cpu_slice == 0 {
        let span = space / u64::from(workers);
        return Placement {
            span,
            origin: u64::from(cpu) * span,
        };
    }
    if cpu < cpus {
        return Placement {
            span: cpu_slice,
            origin: u64::from(cpu) * cpu_slice,
        };
    }
    let cpu_space = cpu_slice * u64::from(cpus);
    let gpu_span = (space - cpu_space) / u64::from(gpus);
    let gpu_index = u64::from(cpu - cpus);
    Placement {
        span: gpu_span,
        origin: cpu_space + gpu_index * gpu_span,
    }
}

/// How many counters this worker may use before the grind word advances.
///
/// Cpu 0 alone owns the full 32-bit counter. A nonzero solver cpu keeps the
/// 24-bit slice at that high byte, and several solver processes stay disjoint.
/// CPU-only workers in one process split the space into equal contiguous
/// spans. With a GPU in the process, each CPU keeps `CPU_SLICE` and the GPUs
/// share the remainder. `cpu` is the worker index. GPU workers are the last
/// `gpus` indexes.
pub fn counter_span(cpu: u32, workers: u32, gpus: u32) -> u64 {
    placement(cpu, workers, gpus).span
}

/// First absolute counter for `offset` inside `counter_span`.
pub fn counter_start(cpu: u32, workers: u32, gpus: u32, offset: u64) -> u64 {
    let place = placement(cpu, workers, gpus);
    if workers.max(1) == 1 && cpu != 0 {
        place.origin | (offset & MAX_HASHES)
    } else {
        place.origin + offset
    }
}

/// Bytes that identify the block, after `apply_template`. The grind word and
/// the tail are not included, so a repeated job can resume the counter.
pub fn key_prefix(job: &Job) -> [u8; KEY_PREFIX_LEN] {
    let mut prefix = [0u8; KEY_PREFIX_LEN];
    prefix[..HEADER_LEN].copy_from_slice(&job.header);
    prefix[HEADER_LEN..HEADER_LEN + 3].copy_from_slice(&SOL_MARKER);
    prefix[HEADER_LEN + 3..].copy_from_slice(&job.solution[..GRIND_AT]);
    prefix
}

fn write_solution_tail(job: &Job, solution: &mut [u8]) {
    solution[GRIND_AT..GRIND_AT + 4].copy_from_slice(&job.grind.to_le_bytes());
    solution[TAIL_AT..TAIL_AT + TAIL_LEN].fill(0);
    let n = job.fixed_nonce_bytes.min(TAIL_LEN);
    solution[TAIL_AT..TAIL_AT + n].copy_from_slice(&job.nonce[..n]);
    // The counter is written later, at `counter_tail_offset`. Bytes after it
    // stay zero. At 11 pool bytes that counter fills the tail, so nothing remains.
    if job.fixed_nonce_bytes <= COUNTER_BYTES {
        let lock_at = COUNTER_BYTES + COUNTER_BYTES;
        solution[TAIL_AT + lock_at..TAIL_AT + TAIL_LEN].copy_from_slice(&job.lock);
    }
}

pub fn apply_template(job: &mut Job) {
    if !job.update_required {
        return;
    }
    job.update_required = false;

    let n = job.fixed_nonce_bytes;
    if !job.pre_cleared {
        if job.merged {
            job.header[4..100].fill(0);
            job.header[NBITS_OFFSET..NBITS_OFFSET + 4].fill(0);
            job.header[NONCE_OFFSET..HEADER_LEN].fill(0);
            job.solution[8..72].fill(0);
        } else {
            job.header[NONCE_OFFSET..HEADER_LEN].fill(0);
            job.header[NONCE_OFFSET..NONCE_OFFSET + n].copy_from_slice(&job.nonce[..n]);
        }
    } else {
        job.header[NONCE_OFFSET..HEADER_LEN].fill(0);
    }
}

/// Add the previous batch onto `offset` and return how many hashes still fit
/// in `span`. Zero means that window is finished and the caller rolls it.
pub fn batch_len(job: &mut Job, work_size: usize, span: u64) -> usize {
    job.offset = job.offset.wrapping_add(job.hashes);
    if span == 0 || job.offset >= span {
        return 0;
    }
    let remaining = span - job.offset;
    let room = usize::try_from(remaining).unwrap_or(usize::MAX);
    work_size.min(room)
}

pub fn build_block(job: &Job) -> [u8; BLOCK_SIZE] {
    let mut block = [0u8; BLOCK_SIZE];
    block[..HEADER_LEN].copy_from_slice(&job.header);
    block[HEADER_LEN..HEADER_LEN + 3].copy_from_slice(&SOL_MARKER);
    block[HEADER_LEN + 3..].copy_from_slice(&job.solution);
    write_solution_tail(job, &mut block[HEADER_LEN + 3..]);
    block
}

pub struct ShareFields {
    pub job_id: String,
    pub ntime_hex: String,
    pub extra_hex: String,
    /// Solution hex the pool expects, including the `fd4005` marker.
    pub solution_hex: String,
}

pub fn share_fields(job: &Job, nonce: u32, pool_solution_hex: &str) -> ShareFields {
    let mut solution = job.solution;
    write_solution_tail(job, &mut solution);
    let at = TAIL_AT + counter_tail_offset(job);
    solution[at..at + COUNTER_BYTES].copy_from_slice(&nonce.to_le_bytes());

    let ntime = &job.header[NTIME_OFFSET..NTIME_OFFSET + 4];
    let extra = [0u8; 32];
    let extra_len = 32usize.saturating_sub(job.fixed_nonce_bytes);
    let worker_hex = format!("fd4005{}", hex_encode(&solution));
    ShareFields {
        job_id: job.job_id.clone(),
        ntime_hex: hex_encode(ntime),
        extra_hex: hex_encode(&extra[..extra_len]),
        solution_hex: splice_solution(&worker_hex, pool_solution_hex),
    }
}

/// The solution field must be hex and nothing else. The returned text is the
/// lowercase encoding of those bytes. An empty field, an odd length, or any
/// byte that is not a hex digit is rejected, including a space or a non-ASCII tail.
pub fn parsed_solution_hex(field: &str) -> Result<String, Error> {
    Ok(hex_encode(&decode_solution_field(field)?))
}

fn decode_solution_field(field: &str) -> Result<Vec<u8>, Error> {
    if field.is_empty() || field.len() % 2 != 0 || !field.is_ascii() {
        return Err(bad_job("Solution must be even-length hex"));
    }
    let raw = field.as_bytes();
    let mut out = Vec::with_capacity(raw.len() / 2);
    let mut index = 0;
    while index < raw.len() {
        let hi = nibble(raw[index], index)?;
        let lo = nibble(raw[index + 1], index + 1)?;
        out.push((hi << 4) | lo);
        index += 2;
    }
    if out.len() > SOLUTION_LEN {
        return Err(bad_job(format!(
            "Solution is longer than {SOLUTION_LEN} bytes"
        )));
    }
    Ok(out)
}

/// Index `at` moved onto a char boundary. `forward` walks toward the end.
fn boundary_at(text: &str, at: usize, forward: bool) -> usize {
    let mut index = at.min(text.len());
    if forward {
        while index < text.len() && !text.is_char_boundary(index) {
            index += 1;
        }
    } else {
        while index > 0 && !text.is_char_boundary(index) {
            index -= 1;
        }
    }
    index
}

/// Put the pool's original solution prefix back in front of the worker's nonce tail.
///
/// Merged-mining jobs hash with the middle of the solution cleared. The submit
/// has to carry the pool's MMR roots, which are the first 72 bytes of the
/// solution the pool sent (144 hex characters after the 3-byte marker).
/// A non-ASCII byte is not sliced in the middle of a character.
pub fn splice_solution(worker_hex: &str, pool_hex: &str) -> String {
    if pool_hex.len() <= 143 {
        return worker_hex.to_string();
    }
    let marker_end = boundary_at(worker_hex, 6.min(worker_hex.len()), false);
    let pool_end = boundary_at(pool_hex, 144.min(pool_hex.len()), false);
    let mut full = String::with_capacity(worker_hex.len().max(marker_end + pool_end));
    full.push_str(&worker_hex[..marker_end]);
    full.push_str(&pool_hex[..pool_end]);
    if worker_hex.len() > 150 {
        let tail = boundary_at(worker_hex, 150, true);
        full.push_str(&worker_hex[tail..]);
    }
    full
}

pub fn format_share(job: &Job, nonce: u32) -> String {
    let fields = share_fields(job, nonce, "");
    format!(
        "sol: {} {} {} {} {}",
        job.pool_index, fields.job_id, fields.ntime_hex, fields.extra_hex, fields.solution_hex
    )
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0xf) as usize] as char);
    }
    out
}

struct Cursor<'a> {
    s: &'a [u8],
    i: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn take_field_byte(&mut self) -> u8 {
        match self.peek() {
            Some(byte) if byte != b' ' => {
                self.i += 1;
                byte
            }
            _ => 0,
        }
    }

    fn expect_space(&mut self) -> Result<(), Error> {
        if self.peek() == Some(b' ') {
            self.i += 1;
            Ok(())
        } else {
            Err(bad_job(format!("Expected a space at offset={}", self.i)))
        }
    }

    fn hex_byte(&mut self) -> Result<u8, Error> {
        if self.i + 1 >= self.s.len() {
            return Err(bad_job(format!("Truncated hex at offset={}", self.i)));
        }
        let hi = nibble(self.s[self.i], self.i)?;
        let lo = nibble(self.s[self.i + 1], self.i + 1)?;
        self.i += 2;
        Ok((hi << 4) | lo)
    }
}

fn nibble(byte: u8, offset: usize) -> Result<u8, Error> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(bad_job(format!(
            "Invalid hex at offset={offset} byte={byte}"
        ))),
    }
}
