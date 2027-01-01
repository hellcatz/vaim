// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Process errors. `main` logs the component and the message once.

use std::fmt;

/// Why a call failed. The log line does not include this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// A flag, a config value, or a usage message.
    Config,
    /// A connect, resolve, or TLS failure.
    Network,
    /// A Stratum or job-protocol failure.
    Protocol,
    /// A file or process read or write failure.
    Io,
    /// A GPU or OpenCL failure.
    Gpu,
    /// A worker, solver, or other internal failure.
    Internal,
}

/// A failure to show the user, or to pass across a module.
///
/// An empty component means the caller has not chosen one yet.
/// [`Error::component`] reports `main` in that case.
pub struct Error {
    component: &'static str,
    kind: ErrorKind,
    message: String,
}

impl Error {
    pub(crate) fn new(
        component: &'static str,
        kind: ErrorKind,
        message: impl Into<String>,
    ) -> Self {
        Self {
            component,
            kind,
            message: message.into(),
        }
    }

    pub(crate) fn config(message: impl Into<String>) -> Self {
        Self::new("config", ErrorKind::Config, message)
    }

    pub(crate) fn network(component: &'static str, message: impl Into<String>) -> Self {
        Self::new(component, ErrorKind::Network, message)
    }

    pub(crate) fn io(component: &'static str, message: impl Into<String>) -> Self {
        Self::new(component, ErrorKind::Io, message)
    }

    pub(crate) fn internal(component: &'static str, message: impl Into<String>) -> Self {
        Self::new(component, ErrorKind::Internal, message)
    }

    pub(crate) fn gpu(message: impl Into<String>) -> Self {
        Self::new("gpu", ErrorKind::Gpu, message)
    }

    /// Job-protocol failure. The fatal log uses the `job` component.
    pub(crate) fn protocol(message: impl Into<String>) -> Self {
        Self::new("job", ErrorKind::Protocol, message)
    }

    /// No component yet. [`Error::or_component`] can set one.
    pub(crate) fn bare(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self::new("", kind, message)
    }

    /// Set the component only when this error does not have one yet.
    pub(crate) fn or_component(mut self, component: &'static str) -> Self {
        if self.component.is_empty() {
            self.component = component;
        }
        self
    }

    /// Component for the fatal log. An unset component is `main`.
    pub fn component(&self) -> &'static str {
        if self.component.is_empty() {
            "main"
        } else {
            self.component
        }
    }

    /// Text after the component. This is the whole user-facing message.
    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Error")
            .field("component", &self.component())
            .field("kind", &self.kind)
            .field("message", &self.message)
            .finish()
    }
}

impl std::error::Error for Error {}
