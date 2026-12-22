// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! `--completions bash` prints a bash completion script, or installs it.

#[cfg(target_os = "linux")]
use std::io::Write;
use std::io::{self, IsTerminal};
#[cfg(target_os = "linux")]
use std::path::PathBuf;

use crate::help;
use crate::log;

const SHELLS: &[&str] = &["bash"];

pub(crate) fn requested(args: &[String]) -> bool {
    args.iter()
        .any(|arg| arg == "--completions" || arg.starts_with("--completions="))
}

/// Print or install completion. This does not load a config or start mining.
pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let shell = shell_from(args)?;
    if !SHELLS.contains(&shell.as_str()) {
        let supported = SHELLS.join(", ");
        return Err(log::fail(
            "config",
            format!("Unknown shell shell={shell}; supported: {supported}"),
        ));
    }
    let script = help::bash_completion_script(&SHELLS.join(" "));
    if !io::stdout().is_terminal() {
        println!("{script}");
        return Ok(());
    }
    install_for_user(&script)
}

fn shell_from(args: &[String]) -> Result<String, String> {
    for (index, arg) in args.iter().enumerate() {
        if let Some(value) = arg.strip_prefix("--completions=") {
            if value.is_empty() {
                return Err(missing_shell());
            }
            return Ok(value.to_string());
        }
        if arg == "--completions" {
            let Some(value) = args.get(index + 1) else {
                return Err(missing_shell());
            };
            if value.is_empty() {
                return Err(missing_shell());
            }
            return Ok(value.clone());
        }
    }
    Err(missing_shell())
}

fn missing_shell() -> String {
    log::fail("config", "Missing value for flag=--completions")
}

#[cfg(target_os = "linux")]
fn install_for_user(script: &str) -> Result<(), String> {
    let path = completion_file()?;
    let parent = path
        .parent()
        .ok_or_else(|| log::fail("config", "Bash completion path has no directory"))?;
    std::fs::create_dir_all(parent).map_err(|err| {
        log::fail(
            "config",
            format!("Cannot create {}: {err}", parent.display()),
        )
    })?;
    let mut file = std::fs::File::create(&path)
        .map_err(|err| log::fail("config", format!("Cannot write {}: {err}", path.display())))?;
    writeln!(file, "{script}")
        .map_err(|err| log::fail("config", format!("Cannot write {}: {err}", path.display())))?;
    let shown = path.display().to_string();
    println!("Installed bash completion at {shown}");
    println!("source {}", shell_quote(&shown));
    println!("New terminals pick this up on their own.");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn install_for_user(_script: &str) -> Result<(), String> {
    Err(log::fail(
        "config",
        "Bash completion install is not supported on this platform. Redirect output to print the script.",
    ))
}

#[cfg(target_os = "linux")]
fn completion_file() -> Result<PathBuf, String> {
    Ok(data_home()?
        .join("bash-completion")
        .join("completions")
        .join("vaim"))
}

#[cfg(target_os = "linux")]
fn data_home() -> Result<PathBuf, String> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return Ok(PathBuf::from(xdg));
        }
    }
    let home = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| log::fail("config", "HOME is not set; cannot install bash completion"))?;
    Ok(PathBuf::from(home).join(".local").join("share"))
}

#[cfg(target_os = "linux")]
fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}
