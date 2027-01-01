// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! SOCKS5 client for one pool connection. RFC 1928 and RFC 1929.
//!
//! The password is written only on the proxy socket. Errors name the failure
//! and do not repeat the proxy URL.

use std::io::{ErrorKind as IoKind, Read, Write};
use std::net::{IpAddr, TcpStream};

use crate::error::{Error, ErrorKind};

fn socks_err(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Network, message)
}

/// One SOCKS5 proxy. `username` and `password` are both set or both absent.
#[derive(Clone)]
pub struct Proxy {
    pub host: String,
    pub port: u16,
    pub username: Option<String>,
    pub password: Option<String>,
}

/// `socks5://`, `socks5h://`, or `host:port`. A hostname is resolved by the proxy.
pub fn parse_proxy(raw: &str) -> Result<Proxy, Error> {
    let input = raw.trim();
    if input.is_empty() {
        return Err(socks_err("Proxy URL is empty"));
    }
    if input.chars().any(|ch| ch.is_control()) {
        return Err(socks_err("Proxy URL is invalid"));
    }
    let rest = if let Some(mark) = input.find("://") {
        let scheme = &input[..mark];
        if !scheme.eq_ignore_ascii_case("socks5") && !scheme.eq_ignore_ascii_case("socks5h") {
            return Err(socks_err("Unsupported proxy scheme"));
        }
        &input[mark + 3..]
    } else {
        input
    };
    if rest.is_empty() {
        return Err(socks_err("Proxy URL is invalid"));
    }
    let (userinfo, hostport) = match rest.rfind('@') {
        Some(at) => (&rest[..at], &rest[at + 1..]),
        None => ("", rest),
    };
    let (username, password) = credentials(userinfo)?;
    let (host, port_raw) =
        crate::stratum::split_host_port(hostport).map_err(|_| socks_err("Proxy URL is invalid"))?;
    let Some(port_raw) = port_raw else {
        return Err(socks_err("Proxy URL is missing a port"));
    };
    if host.is_empty() || host.chars().any(|ch| ch.is_whitespace()) {
        return Err(socks_err("Proxy URL is invalid"));
    }
    if !port_raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(socks_err("Proxy port is invalid"));
    }
    let port: u16 = port_raw
        .parse()
        .map_err(|_| socks_err("Proxy port is invalid"))?;
    if port == 0 {
        return Err(socks_err("Proxy port is invalid"));
    }
    Ok(Proxy {
        host: host.to_string(),
        port,
        username,
        password,
    })
}

fn credentials(userinfo: &str) -> Result<(Option<String>, Option<String>), Error> {
    if userinfo.is_empty() {
        return Ok((None, None));
    }
    let Some((user, pass)) = userinfo.split_once(':') else {
        return Err(socks_err("Proxy username or password is invalid"));
    };
    if user.is_empty()
        || pass.is_empty()
        || user.len() > 255
        || pass.len() > 255
        || user.chars().any(|ch| ch.is_control())
        || pass.chars().any(|ch| ch.is_control())
    {
        return Err(socks_err("Proxy username or password is invalid"));
    }
    Ok((Some(user.to_string()), Some(pass.to_string())))
}

/// Greeting, optional RFC 1929 auth, then CONNECT. `tcp` already has deadlines.
pub fn handshake<F>(
    tcp: &mut TcpStream,
    proxy: &Proxy,
    dest_host: &str,
    dest_port: u16,
    mut stop: F,
) -> Result<(), Error>
where
    F: FnMut() -> bool,
{
    if stop() {
        return Err(socks_err("stopped during SOCKS5 handshake"));
    }
    let method = if proxy.username.is_some() { 0x02 } else { 0x00 };
    write_all(tcp, &[0x05, 0x01, method], &mut stop)?;
    let reply = read_exact(tcp, 2, &mut stop)?;
    if reply[0] != 0x05 {
        return Err(socks_err("SOCKS5 proxy sent a bad version"));
    }
    if reply[1] == 0xff {
        return Err(socks_err("SOCKS5 proxy rejected the authentication method"));
    }
    if reply[1] != method {
        return Err(socks_err("SOCKS5 proxy selected an unexpected method"));
    }
    if method == 0x02 {
        authenticate(tcp, proxy, &mut stop)?;
    }
    let request = connect_request(dest_host, dest_port)?;
    write_all(tcp, &request, &mut stop)?;
    read_reply(tcp, &mut stop)
}

fn authenticate<F>(tcp: &mut TcpStream, proxy: &Proxy, stop: &mut F) -> Result<(), Error>
where
    F: FnMut() -> bool,
{
    let Some(user) = proxy.username.as_deref() else {
        return Err(socks_err("Proxy username or password is invalid"));
    };
    let Some(pass) = proxy.password.as_deref() else {
        return Err(socks_err("Proxy username or password is invalid"));
    };
    if user.is_empty() || pass.is_empty() || user.len() > 255 || pass.len() > 255 {
        return Err(socks_err("Proxy username or password is invalid"));
    }
    let mut msg = Vec::with_capacity(3 + user.len() + pass.len());
    msg.push(0x01);
    msg.push(user.len() as u8);
    msg.extend_from_slice(user.as_bytes());
    msg.push(pass.len() as u8);
    msg.extend_from_slice(pass.as_bytes());
    write_all(tcp, &msg, stop)?;
    let status = read_exact(tcp, 2, stop)?;
    if status[0] != 0x01 {
        return Err(socks_err("SOCKS5 proxy sent a bad authentication version"));
    }
    if status[1] != 0x00 {
        return Err(socks_err("SOCKS5 proxy rejected the username or password"));
    }
    Ok(())
}

fn connect_request(dest_host: &str, dest_port: u16) -> Result<Vec<u8>, Error> {
    let mut req = vec![0x05, 0x01, 0x00];
    if let Ok(ip) = dest_host.parse::<IpAddr>() {
        match ip {
            IpAddr::V4(addr) => {
                req.push(0x01);
                req.extend_from_slice(&addr.octets());
            }
            IpAddr::V6(addr) => {
                req.push(0x04);
                req.extend_from_slice(&addr.octets());
            }
        }
    } else {
        let bytes = dest_host.as_bytes();
        if bytes.is_empty() {
            return Err(socks_err("SOCKS5 destination host is invalid"));
        }
        if bytes.len() > 255 {
            return Err(socks_err("SOCKS5 destination host is too long"));
        }
        req.push(0x03);
        req.push(bytes.len() as u8);
        req.extend_from_slice(bytes);
    }
    req.extend_from_slice(&dest_port.to_be_bytes());
    Ok(req)
}

fn read_reply<F>(tcp: &mut TcpStream, stop: &mut F) -> Result<(), Error>
where
    F: FnMut() -> bool,
{
    let head = read_exact(tcp, 4, stop)?;
    if head[0] != 0x05 {
        return Err(socks_err("SOCKS5 proxy sent a bad version"));
    }
    let addr_len = match head[3] {
        0x01 => 4,
        0x04 => 16,
        0x03 => {
            let len = read_exact(tcp, 1, stop)?;
            if len[0] == 0 {
                return Err(socks_err("SOCKS5 proxy sent a bad address"));
            }
            len[0] as usize
        }
        _ => return Err(socks_err("SOCKS5 proxy sent a bad address")),
    };
    let _addr = read_exact(tcp, addr_len, stop)?;
    let _port = read_exact(tcp, 2, stop)?;
    if head[1] != 0x00 {
        return Err(socks_err(format!(
            "SOCKS5 connect failed reason={}",
            rep_reason(head[1])
        )));
    }
    Ok(())
}

fn rep_reason(rep: u8) -> &'static str {
    match rep {
        0x01 => "general failure",
        0x02 => "connection not allowed",
        0x03 => "network unreachable",
        0x04 => "host unreachable",
        0x05 => "connection refused",
        0x06 => "TTL expired",
        0x07 => "command not supported",
        0x08 => "address type not supported",
        _ => "unknown failure",
    }
}

fn write_all<F>(tcp: &mut TcpStream, bytes: &[u8], stop: &mut F) -> Result<(), Error>
where
    F: FnMut() -> bool,
{
    let mut sent = 0;
    while sent < bytes.len() {
        if stop() {
            return Err(socks_err("stopped during SOCKS5 handshake"));
        }
        match tcp.write(&bytes[sent..]) {
            Ok(0) => return Err(socks_err("SOCKS5 proxy closed the connection")),
            Ok(size) => sent += size,
            Err(err) if err.kind() == IoKind::Interrupted => {}
            Err(err) => return Err(io_message(err)),
        }
    }
    Ok(())
}

fn read_exact<F>(tcp: &mut TcpStream, size: usize, stop: &mut F) -> Result<Vec<u8>, Error>
where
    F: FnMut() -> bool,
{
    let mut buf = vec![0; size];
    let mut filled = 0;
    while filled < size {
        if stop() {
            return Err(socks_err("stopped during SOCKS5 handshake"));
        }
        match tcp.read(&mut buf[filled..]) {
            Ok(0) => return Err(socks_err("SOCKS5 proxy closed the connection")),
            Ok(size) => filled += size,
            Err(err) if err.kind() == IoKind::Interrupted => {}
            Err(err) => return Err(io_message(err)),
        }
    }
    Ok(buf)
}

fn io_message(err: std::io::Error) -> Error {
    match err.kind() {
        IoKind::TimedOut | IoKind::WouldBlock => socks_err("SOCKS5 proxy timed out"),
        IoKind::UnexpectedEof
        | IoKind::ConnectionAborted
        | IoKind::ConnectionReset
        | IoKind::BrokenPipe => socks_err("SOCKS5 proxy closed the connection"),
        _ => socks_err("SOCKS5 proxy failed"),
    }
}
