// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Command line, JSON config, and remote config fetch.

mod cli;
mod fetch;
mod file;

pub(crate) use cli::{
    background_log_path, open_background_log, parse_args, prepare_child_launch, wants_detach, Cli,
    DETACHED_ENV, SECRET_ENV,
};
pub use fetch::{config_redirect_stays_on_host, reject_config_userinfo};
pub(crate) use file::{foundation_warning, Background, Config, GpuPlan, HashMode, OpenClMode};
pub use file::{load_config_json, LoadedConfig};
