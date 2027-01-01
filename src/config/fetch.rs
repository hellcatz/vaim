// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Remote JSON config over HTTP.
//! A redirect to another http(s) URL is followed, up to two times.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use crate::error::Error;
use crate::stratum::AGENT;

/// One connect or one read. The whole fetch, including redirects, stops at the deadline.
const CONFIG_IO: Duration = Duration::from_secs(10);

const CONFIG_DEADLINE: Duration = Duration::from_secs(20);

pub(in crate::config) fn fetch_config(url: &str, redirects: u8) -> Result<(String, String), Error> {
    fetch_config_until(url, redirects, Instant::now() + CONFIG_DEADLINE)
}

/// Reject a URL whose authority carries a username or password.
/// The error text does not repeat either value.
pub fn reject_config_userinfo(url: &str) -> Result<(), Error> {
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let hostport = match rest.split_once('/') {
        Some((host, _)) => host,
        None => rest,
    };
    if hostport.contains('@') {
        return Err(Error::config(
            "Config URL must not include a username or password",
        ));
    }
    Ok(())
}

/// A redirect may change the path. It may not change the host.
pub fn config_redirect_stays_on_host(from: &str, location: &str) -> Result<(), Error> {
    reject_config_userinfo(from)?;
    reject_config_userinfo(location)?;
    let from_host = config_host(from)?;
    let next_host = config_host(location)?;
    if !from_host.eq_ignore_ascii_case(&next_host) {
        return Err(Error::config("Config URL redirected to a different host"));
    }
    Ok(())
}

fn config_host(url: &str) -> Result<String, Error> {
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let hostport = match rest.split_once('/') {
        Some((host, _)) => host,
        None => rest,
    };
    if hostport.is_empty() {
        return Err(Error::config("Config URL is missing a host"));
    }
    let (host, _) = crate::stratum::split_host_port(hostport)
        .map_err(|_| Error::config("Config URL is missing a host"))?;
    if host.is_empty() {
        return Err(Error::config("Config URL is missing a host"));
    }
    Ok(host.to_ascii_lowercase())
}

fn config_has_line_break(value: &str) -> bool {
    value.bytes().any(|byte| byte == b'\r' || byte == b'\n')
}

fn fetch_config_until(
    url: &str,
    redirects: u8,
    deadline: Instant,
) -> Result<(String, String), Error> {
    if config_has_line_break(url) {
        return Err(Error::config("Config URL contains a line break"));
    }
    reject_config_userinfo(url)?;
    if Instant::now() >= deadline {
        return Err(Error::network("config", "Config URL timed out"));
    }
    if redirects > 2 {
        return Err(Error::network(
            "config",
            "Config URL redirected too many times",
        ));
    }
    let tls = url.starts_with("https://");
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let (hostport, path) = match rest.split_once('/') {
        Some((host, path)) => (host, format!("/{path}")),
        None => (rest, "/".to_string()),
    };
    if hostport.is_empty() {
        return Err(Error::config("Config URL is missing a host"));
    }
    let (host, port_text) = crate::stratum::split_host_port(hostport)
        .map_err(|_| Error::config("Config URL is missing a host"))?;
    let port = if let Some(port_text) = port_text {
        port_text
            .parse::<u16>()
            .map_err(|_| Error::config(format!("Invalid config port value={port_text}")))?
    } else if tls {
        443
    } else {
        80
    };
    let bytes = http_exchange(host, port, &path, tls, deadline)?;
    let text = String::from_utf8_lossy(&bytes);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| Error::network("config", "Config URL returned a response with no body"))?;
    let status = head.lines().next().unwrap_or("");
    let code = status.split_whitespace().nth(1).unwrap_or("");
    if matches!(code, "301" | "302" | "303" | "307" | "308") {
        let location = head
            .lines()
            .skip(1)
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("location")
                    .then(|| value.trim().to_string())
            })
            .ok_or_else(|| Error::network("config", "Config URL redirected without an address"))?;
        if config_has_line_break(&location) {
            return Err(Error::config("Config URL redirect contains a line break"));
        }
        reject_config_userinfo(&location)?;
        if url.starts_with("https://") && location.starts_with("http://") {
            return Err(Error::config("Config URL redirected from https to http"));
        }
        if !(location.starts_with("http://") || location.starts_with("https://")) {
            return Err(Error::config(
                "Config URL redirected without an http address",
            ));
        }
        config_redirect_stays_on_host(url, &location)?;
        return fetch_config_until(&location, redirects + 1, deadline);
    }
    if code != "200" {
        return Err(Error::config(format!("Config URL returned status={code}")));
    }
    Ok((body.to_string(), url.to_string()))
}

fn config_budget(deadline: Instant) -> Result<Duration, Error> {
    let now = Instant::now();
    if now >= deadline {
        return Err(Error::network("config", "Config URL timed out"));
    }
    let left = deadline.saturating_duration_since(now);
    if left.is_zero() {
        return Err(Error::network("config", "Config URL timed out"));
    }
    Ok(left.min(CONFIG_IO))
}

fn http_exchange(
    host: &str,
    port: u16,
    path: &str,
    tls: bool,
    deadline: Instant,
) -> Result<Vec<u8>, Error> {
    let addrs = (host, port).to_socket_addrs().map_err(|err| {
        Error::network(
            "config",
            format!("Cannot resolve config host={host}: {err}"),
        )
    })?;
    let mut last = Error::network("config", format!("Cannot resolve config host={host}"));
    let mut tried = false;
    for addr in addrs {
        tried = true;
        match http_exchange_one(host, port, path, tls, &addr, deadline) {
            Ok(body) => return Ok(body),
            Err(err) => last = err,
        }
    }
    if !tried {
        return Err(Error::network(
            "config",
            format!("Cannot resolve config host={host}"),
        ));
    }
    Err(last)
}

fn config_host_header(host: &str, port: u16, tls: bool) -> String {
    let shown = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    if (!tls && port == 80) || (tls && port == 443) {
        shown
    } else {
        format!("{shown}:{port}")
    }
}

fn http_exchange_one(
    host: &str,
    port: u16,
    path: &str,
    tls: bool,
    addr: &SocketAddr,
    deadline: Instant,
) -> Result<Vec<u8>, Error> {
    let budget = config_budget(deadline)?;
    let mut tcp = TcpStream::connect_timeout(addr, budget).map_err(|err| {
        if err.kind() == std::io::ErrorKind::TimedOut && budget < CONFIG_IO {
            Error::network("config", "Config URL timed out")
        } else {
            Error::network("config", format!("Cannot connect to the config URL: {err}"))
        }
    })?;
    let budget = config_budget(deadline)?;
    tcp.set_read_timeout(Some(budget)).ok();
    tcp.set_write_timeout(Some(budget)).ok();
    let host_header = config_host_header(host, port, tls);
    if config_has_line_break(path)
        || config_has_line_break(host)
        || config_has_line_break(&host_header)
    {
        return Err(Error::config("Config URL contains a line break"));
    }
    let request = format!(
        "GET {path} HTTP/1.0\r\nHost: {host_header}\r\nConnection: close\r\nUser-Agent: {AGENT}\r\n\r\n"
    );
    if tls {
        let config = crate::tls::verified_tls_config().map_err(|err| {
            Error::network("config", format!("Cannot build the TLS connector: {err}"))
        })?;
        let mut stream = crate::tls::tls_handshake(config, host, tcp, || false).map_err(|err| {
            Error::network(
                "config",
                format!("Cannot start TLS for the config URL: {err}"),
            )
        })?;
        stream.write_all(request.as_bytes()).map_err(|err| {
            Error::network("config", format!("Cannot send the config request: {err}"))
        })?;
        read_limited(&mut stream, deadline, budget)
    } else {
        tcp.write_all(request.as_bytes()).map_err(|err| {
            Error::network("config", format!("Cannot send the config request: {err}"))
        })?;
        read_limited(&mut tcp, deadline, budget)
    }
}

fn read_limited(
    reader: &mut impl Read,
    deadline: Instant,
    budget: Duration,
) -> Result<Vec<u8>, Error> {
    const CAP: usize = 1_048_576;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut probe = [0u8; 1];
    loop {
        if Instant::now() >= deadline {
            return Err(Error::network("config", "Config URL timed out"));
        }
        let at_cap = buf.len() >= CAP;
        let read = if at_cap {
            reader.read(&mut probe)
        } else {
            let room = CAP - buf.len();
            let count = room.min(chunk.len());
            reader.read(&mut chunk[..count])
        };
        match read {
            Ok(0) => break,
            Ok(size) if !at_cap => buf.extend_from_slice(&chunk[..size]),
            Ok(_) => return Err(Error::config("Config URL is larger than 1 MiB")),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                if buf.is_empty() {
                    return Err(Error::network(
                        "config",
                        format!("Cannot read the config URL: {err}"),
                    ));
                }
                break;
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::TimedOut
                    || err.kind() == std::io::ErrorKind::WouldBlock =>
            {
                if budget < CONFIG_IO || Instant::now() >= deadline {
                    return Err(Error::network("config", "Config URL timed out"));
                }
                return Err(Error::network(
                    "config",
                    format!("Cannot read the config URL: {err}"),
                ));
            }
            Err(err)
                if err
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("close_notify") =>
            {
                if buf.is_empty() {
                    return Err(Error::network(
                        "config",
                        format!("Cannot read the config URL: {err}"),
                    ));
                }
                break;
            }
            Err(err) => {
                return Err(Error::network(
                    "config",
                    format!("Cannot read the config URL: {err}"),
                ))
            }
        }
    }
    Ok(buf)
}
