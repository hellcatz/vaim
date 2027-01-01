// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! One console format for the miner. Native code calls `vaim_log`.

use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

static STARTED: OnceLock<Instant> = OnceLock::new();
static STAMPED: AtomicBool = AtomicBool::new(false);
static COLOR_ENABLED: AtomicBool = AtomicBool::new(true);

#[derive(Clone, Copy)]
pub enum Level {
    Info,
    Warn,
    Error,
    Debug,
}

impl Level {
    fn label(self) -> &'static str {
        match self {
            Level::Info => "INFO",
            Level::Warn => "WARN",
            Level::Error => "ERROR",
            Level::Debug => "DEBUG",
        }
    }

    fn stderr(self) -> bool {
        matches!(self, Level::Warn | Level::Error)
    }

    fn from_c(level: i32) -> Self {
        match level {
            1 => Level::Warn,
            2 => Level::Error,
            3 => Level::Debug,
            _ => Level::Info,
        }
    }
}

fn started() -> Instant {
    *STARTED.get_or_init(Instant::now)
}

pub fn info(component: &str, message: &str) {
    emit(Level::Info, component, message);
}

pub fn warn(component: &str, message: &str) {
    emit(Level::Warn, component, message);
}

pub fn error(component: &str, message: &str) {
    emit(Level::Error, component, message);
}

pub fn debug(component: &str, message: &str) {
    emit(Level::Debug, component, message);
}

/// Keep the C ABI logger in the binary. Native code calls it by name.
pub fn anchor() {
    std::hint::black_box(vaim_log as *const ());
}

/// `--no-color` forces plain text. A terminal still colors the log unless this is set.
pub fn configure(args: &[String]) {
    if args_disable_color(args) {
        COLOR_ENABLED.store(false, Ordering::Relaxed);
    }
}

/// False after `--no-color`. This does not look at the terminal or `NO_COLOR`.
pub fn color_enabled() -> bool {
    COLOR_ENABLED.load(Ordering::Relaxed)
}

/// Let a Windows console show ANSI color. Other targets do nothing.
pub fn enable_console_color() {
    #[cfg(windows)]
    enable_virtual_terminal();
}

fn args_disable_color(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--no-color")
}

fn emit(level: Level, component: &str, message: &str) {
    let elapsed = started().elapsed().as_secs_f64();
    if !STAMPED.swap(true, Ordering::Relaxed) {
        write_line(
            Level::Info,
            "main",
            &format!("Started at {}", local_stamp()),
            0.0,
        );
    }
    write_line(level, component, &flatten(message), elapsed);
}

fn write_line(level: Level, component: &str, message: &str, elapsed: f64) {
    let color = COLOR_ENABLED.load(Ordering::Relaxed) && is_terminal(level.stderr());
    let line = if color {
        #[cfg(windows)]
        enable_virtual_terminal();
        paint(level, elapsed, component, message)
    } else {
        format_line(elapsed, level.label(), component, message)
    };
    if level.stderr() {
        let mut out = io::stderr().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    } else {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn is_terminal(stderr: bool) -> bool {
    if stderr {
        io::stderr().is_terminal()
    } else {
        io::stdout().is_terminal()
    }
}

/// Dim the elapsed time, color the level, and bold the component. The message stays plain.
fn paint(level: Level, elapsed: f64, component: &str, message: &str) -> String {
    let stamp = format!("[{elapsed:>9.3}]");
    let label = format!("{:<5}", level.label());
    let code = match level {
        Level::Info => "32",
        Level::Warn => "33",
        Level::Error => "1;31",
        Level::Debug => "36",
    };
    format!(
        "\u{1b}[2m{stamp}\u{1b}[0m \u{1b}[{code}m{label}\u{1b}[0m \u{1b}[1m{component}\u{1b}[0m: {message}"
    )
}

#[cfg(windows)]
fn enable_virtual_terminal() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    // SAFETY: enable_vt only touches the two standard-handle console modes.
    // Once runs that one time.
    ONCE.call_once(|| unsafe {
        // STD_OUTPUT_HANDLE is -11, STD_ERROR_HANDLE is -12.
        enable_vt(0xFFFF_FFF5);
        enable_vt(0xFFFF_FFF4);
    });
}

/// # Safety
/// `handle_id` is a standard-handle id. A null handle and
/// `INVALID_HANDLE_VALUE` are rejected before the mode is read or written.
/// `mode` is a local `u32`.
#[cfg(windows)]
unsafe fn enable_vt(handle_id: u32) {
    // SAFETY: kernel32 console APIs. The handle is checked before use.
    extern "system" {
        fn GetStdHandle(id: u32) -> *mut libc::c_void;
        fn GetConsoleMode(handle: *mut libc::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(handle: *mut libc::c_void, mode: u32) -> i32;
    }
    let handle = GetStdHandle(handle_id);
    if handle.is_null() || handle == (-1isize as *mut libc::c_void) {
        return;
    }
    let mut mode = 0u32;
    if GetConsoleMode(handle, &mut mode) != 0 {
        SetConsoleMode(handle, mode | 0x0004);
    }
}

fn format_line(elapsed: f64, level: &str, component: &str, message: &str) -> String {
    format!("[{elapsed:>9.3}] {level:<5} {component}: {message}")
}

/// Quote pool-supplied text so it cannot look like a miner log line.
/// The body is flattened, bytes outside printable ASCII (0x20-0x7E) are
/// removed, `"` and `\` are escaped, and `[` `]` become parentheses.
/// The body is at most 240 bytes. Error text, `client.show_message`, and
/// a pool echo of the user agent all pass through here before display.
/// Replace a configured pool password before a received line is formatted.
/// A password shorter than two characters is left alone. The default is `x`,
/// and redacting one character would hide unrelated text.
pub(crate) fn redact_password(line: &str, password: &str) -> String {
    if password.len() < 2 {
        return line.to_string();
    }
    line.replace(password, "***")
}

pub fn pool_field(text: &str) -> String {
    const CAP: usize = 240;
    let flat = printable_ascii(&flatten(text));
    let mut body = String::new();
    for ch in flat.chars() {
        let extra = match ch {
            '"' | '\\' => 2,
            _ => ch.len_utf8(),
        };
        if body.len() + extra > CAP {
            break;
        }
        match ch {
            '"' | '\\' => {
                body.push('\\');
                body.push(ch);
            }
            '[' => body.push('('),
            ']' => body.push(')'),
            _ => body.push(ch),
        }
    }
    format!("\"{body}\"")
}

/// Keep bytes from 0x20 through 0x7E. Every other byte is removed.
pub fn printable_ascii(text: &str) -> String {
    text.bytes()
        .filter(|byte| (0x20..=0x7E).contains(byte))
        .map(|byte| byte as char)
        .collect()
}

fn flatten(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut pending_space = false;
    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' || ch == '\u{9b}' || ch == '\u{9d}' {
            skip_escape(&mut chars, ch);
            continue;
        }
        if ch == '\n' || ch == '\r' || ch == '\t' {
            pending_space = true;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if pending_space {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            pending_space = false;
        }
        out.push(ch);
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Three decimal places, matching the hashrate log lines.
pub(crate) fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

pub(crate) fn skip_escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, intro: char) {
    if intro == '\u{9b}' {
        skip_csi(chars);
        return;
    }
    if intro == '\u{9d}' {
        skip_osc(chars);
        return;
    }
    match chars.peek().copied() {
        Some('[') => {
            chars.next();
            skip_csi(chars);
        }
        Some(']') => {
            chars.next();
            skip_osc(chars);
        }
        Some(_) => {
            chars.next();
        }
        None => {}
    }
}

pub(crate) fn skip_csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for ch in chars.by_ref() {
        if ('@'..='~').contains(&ch) {
            break;
        }
    }
}

pub(crate) fn skip_osc(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(ch) = chars.next() {
        if ch == '\u{7}' {
            break;
        }
        if ch == '\u{1b}' {
            if chars.peek() == Some(&'\\') {
                chars.next();
            }
            break;
        }
    }
}

fn local_stamp() -> String {
    let mut buf = [0u8; 64];
    // SAFETY: buf is a writable 64-byte stack array. The C side writes only
    // when len is at least 20, which this buffer satisfies.
    let ok = unsafe { vaim_local_stamp(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if ok == 0 {
        return "unknown".to_string();
    }
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    let text = String::from_utf8_lossy(&buf[..end]).trim().to_string();
    if text.is_empty() {
        "unknown".to_string()
    } else {
        text
    }
}

// SAFETY: vaim_local_stamp is defined in native/hash_abi.cpp. The caller
// passes a writable buffer of `len` bytes.
extern "C" {
    fn vaim_local_stamp(buf: *mut libc::c_char, len: usize) -> i32;
}

/// Native code reports through the same clock and format.
///
/// # Safety
/// `component` and `message` are each either null or a nul-terminated string
/// that stays alive for this call.
#[no_mangle]
pub unsafe extern "C" fn vaim_log(
    level: i32,
    component: *const libc::c_char,
    message: *const libc::c_char,
) {
    // A panic must not unwind into native code. The result is dropped so the
    // callback returns normally either way.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if component.is_null() || message.is_null() {
            return;
        }
        // SAFETY: the caller upheld the contract above.
        let component = unsafe { std::ffi::CStr::from_ptr(component) }.to_string_lossy();
        let message = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
        emit(Level::from_c(level), &component, &message);
    }));
}
