// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Readable `--help`. Groups, a hanging indent, and the terminal width.
//!
//! Wrapped description lines start in the description column. Headings are
//! bold and flag names are colored only on a terminal, and only when the
//! user did not ask for plain text. `vaim --help OPTION` prints one flag.

use crate::error::Error;
use std::io::{self, IsTerminal, Write};
use std::sync::OnceLock;

struct Item {
    flags: &'static str,
    text: &'static str,
    long: Option<&'static str>,
    names: &'static [&'static str],
}

struct Group {
    title: &'static str,
    items: &'static [Item],
}

const LONG_CONFIG: &str = "\
JSON defaults. Command-line flags override the file.
-c also accepts an http:// or https:// URL. http:// is not encrypted.
A URL ignores api-bind, api-allow, proxy, trust-pool, background, and per-pool trust and proxy.
A redirect that changes the host is refused. The final URL is logged.
With no -c and no URL, vaim loads config.json beside the binary, then the file ccminer.conf when it is present.
config.json.example is the key list. It is not loaded on its own.
Accepted switches include -d, -t, -b, -q, and the pool flags.
Switches that are accepted and ignored: --no-longpoll, --no-gbt, --benchmark, --hide-diff, --show-diff, and --syslog.
Old miner and API value flags that are accepted and ignored: -i, --intensity, -f, --diff-factor, -m, --diff-multiplier, -s, --scantime, -N, --statsavg, -l, --lookup-gap, -L, --launch-config, --cuda-schedule, --cpu-affinity, --max-temp, --max-diff, --max-rate, --max-log-rate, --plimit, --tlimit, --led, --clocks, --pstate, --vote, --resume, --resume-temp, --resume-pause, --api-groups, --api-description, and --api-mcast.
-k, --cert, --api-remote, and --no-stratum are rejected.";

const LONG_CPU: &str = "\
CPU workers, fastest cores first.
--cpu with no count uses every allowed core, including beside --gpu.
With no --cpu, no -t, and no device list, every allowed core is used.
A device list without --cpu or -t leaves the CPU idle.
0 turns the CPU off. With the CPU off and no GPU selected, the miner stops.
The maximum is twice the allowed core count. A higher count is an error.
More workers than cores, up to that maximum, still run and log a warning.
Using every core logs a note.";

const LONG_PRIORITY: &str = "\
0 is idle, 1 is below normal, and 2 is the OS default.
3, 4, and 5 ask for a higher priority.
Only CPU hashing threads change. Pool and control threads stay as they are.
A higher priority that the OS refuses is logged once and mining continues.";

const LONG_GPU: &str = "\
0-based devices, for example 0,1,3-5.
Indexes run from 0 to 15. At most 8 devices are opened.
With no list, every device is opened, up to 8.
Without --cpu or -t, only the selected devices hash.
A device that cannot be opened logs a warning and is skipped.
The miner stops, and does not hash on the CPU, only when none of the requested devices open.";

const LONG_OPENCL: &str = "\
Use this OpenCL platform and no other.
Each GPU is listed once. CPU devices such as llvmpipe are skipped.
The same PCI device on rusticl and a vendor runtime keeps the vendor runtime.
Numbers are 0-based after that choice.
A matching piece of the platform name is enough, for example nvidia or rusticl.";

const LONG_OPENCL_MODE: &str = "\
single hashes one nonce per work-item.
lanes bins each round across the eight carryless cases.
sparse keeps a dirty-lane mask and one thread per nonce.
With no mode, each GPU is timed and the fastest kernel is saved in vaim-tune.txt.
VAIM_OPENCL_MODE selects one kernel for every GPU when this flag and the config key are absent.
A kernel that cannot launch uses single when single matches the CPU.
An unknown flag or config name is an error.
An unknown VAIM_OPENCL_MODE warns and uses lanes.";

const LONG_OPENCL_BATCH: &str = "\
Largest nonce count in one GPU launch.
A power of two from 65536 to 2097152. 64k, 128k, 132k, 256k, 512k, 1m, and 2m
are the same sizes. 131072 is the default.
One scratch buffer holds the launch. A device that cannot hold the request
uses the next smaller size. The scratch log prints requested and nonces.
VAIM_OPENCL_BATCH is used when this flag and the config key are absent.
Any other count is an error.";

const LONG_THERMAL: &str = "\
Pause CPU workers together, and pause each GPU on its own, when its sensor
reads above the limit. Mining resumes once the sensor falls below the limit
by the margin. A missing sensor does not pause mining.
0 leaves a limit off. The margin defaults to 10 when it is not set.
The margin must be below each limit that is turned on.
The control socket command sensors prints the readings as JSON.
pause and resume hold workers and keep the pool connection.";

const LONG_CLEAN: &str = "\
Take a job only when the previous block hash changes.
Any other job is a pool ping and does not change the work in progress.";

const LONG_ALLOW: &str = "\
Accept only these hosts. A non-loopback bind needs this list.
A loopback bind with no list accepts local reads and does not change the miner.
There is no password.
A bare address or W: may quit, seturl, switchpool, pause, and resume.
R: may only read. The longest prefix wins, and R: on that prefix is read-only.";

const LONG_RETRIES: &str = "\
0 stops or switches on the first failure. -1 keeps trying.
A count of 1 or more stops or switches on that failed connect.
One pool waits 300s to connect, pauses 30s, and keeps retrying.
Several pools wait 60s, pause 5s, and switch on the first failed connect.
-R and -T set the pause and the timeout for any pool count.";

const LONG_TRUST: &str = "\
Follow a pool client.reconnect host and port. Off by default.
The wallet and password are sent to the new host.
A different host or port is ignored unless this is set, and the miner reconnects to the configured pool.
The next connection keeps TLS. The configured URL does not change.
A redirect to loopback, a private address, a link-local address, or an unspecified address is refused unless the pool address is already that same kind, including an IPv4-mapped form.
At most 3 redirects are followed on one connection. The DNS lookup times out.
The check resolves the name, and connecting resolves it again, so a DNS change between those lookups can still reach a different address.
An empty host or port stays as it is. The wait is at most 300 seconds and stops when vaim is asked to shut down.
A bad host or port reconnects to the configured pool.
The config key trust-pool is the same switch. A pool in the pools list can set its own.
--trust-pool forces the switch on for every pool.";

const LONG_PROXY: &str = "\
SOCKS5 proxy for every pool connection.
socks5://host:port, socks5h://host:port, or host:port.
A username and password are user:pass@host:port. An IPv6 proxy is [address]:port.
A pool hostname is resolved by the proxy. An IP address is sent as that address.
TLS starts after the tunnel and uses the pool host. The pool certificate is not checked.
The user and password are not logged.
The config key proxy is the same setting. A pool in the pools list can set its own.
--proxy replaces the proxy on every pool. seturl uses this proxy, not another pool's.";

const LONG_BACKGROUND: &str = "\
With no value, output is discarded.
default writes vaim.log next to the vaim binary.
Any other value appends to that path.
If the log cannot be opened, vaim reports the error and exits non-zero before detaching.";

const LONG_COMPLETIONS: &str = "\
bash is the only shell.
On Linux, a terminal installs the script for this user.
Redirect or pipe the command to print the script.
Another platform prints the script only when output is redirected.";

fn mode_help_text() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(crate::hash::mode_help).as_str()
}

fn lanes_width_text() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(crate::hash::lanes_width_help).as_str()
}

fn shown_text(item: &Item) -> &str {
    if item.names == ["mode"] {
        mode_help_text()
    } else if item.names == ["lanes-width"] {
        lanes_width_text()
    } else {
        item.text
    }
}

const GROUPS: &[Group] = &[
    Group {
        title: "Pool",
        items: &[
            Item {
                flags: "-c, --config FILE|URL",
                text: "JSON defaults, or an http(s) URL. Command-line flags override the file.\nBeside the binary: config.json, then the file ccminer.conf.",
                long: Some(LONG_CONFIG),
                names: &["c", "config"],
            },
            Item {
                flags: "-o, --url, --pool URL",
                text: "Pool URL. Repeat to add failover pools.\nDefault: na, eu, ap.luckpool.net SSL 3958, then pool.verus.io SSL 19999.",
                long: None,
                names: &["o", "url", "pool"],
            },
            Item {
                flags: "-u, --user, --wallet WALLET",
                text: "wallet.worker (default: Verus Coin Foundation).",
                long: None,
                names: &["u", "user", "wallet"],
            },
            Item {
                flags: "-p, --pass, --pwd, --password PASS",
                text: "Pool password (default x).",
                long: None,
                names: &["p", "pass", "password", "pwd"],
            },
            Item {
                flags: "-O, --userpass USER:PASS",
                text: "Wallet and password as USER:PASS.",
                long: None,
                names: &["O", "userpass"],
            },
            Item {
                flags: "-a, --algo NAME",
                text: "Name check only. The only name is verus.",
                long: None,
                names: &["a", "algo"],
            },
        ],
    },
    Group {
        title: "CPU",
        items: &[
            Item {
                flags: "--cpu [N]",
                text: "CPU workers, fastest cores first. No count uses every core. 0 turns the CPU off. The maximum is twice the allowed core count. More workers than cores, up to that maximum, log a warning.",
                long: Some(LONG_CPU),
                names: &["cpu"],
            },
            Item {
                flags: "-t, --threads N",
                text: "Same CPU worker count as --cpu. 0 turns the CPU off. The maximum is twice the allowed core count. A higher count is an error. More workers than cores, up to that maximum, still run and log a warning.",
                long: None,
                names: &["t", "threads"],
            },
            Item {
                flags: "--mode MODE",
                text: "CPU hash mode.",
                long: None,
                names: &["mode"],
            },
            Item {
                flags: "--lanes-width N",
                text: "Lane count for every CPU worker.",
                long: None,
                names: &["lanes-width"],
            },
            Item {
                flags: "--retune",
                text: "Measure again and rewrite vaim-tune.txt. A set --mode or --opencl-mode is kept.",
                long: None,
                names: &["retune"],
            },
            Item {
                flags: "--cpu-priority N",
                text: "CPU worker priority from 0 (idle) to 5 (highest). 2 is the OS default.",
                long: Some(LONG_PRIORITY),
                names: &["cpu-priority"],
            },
        ],
    },
    Group {
        title: "GPU",
        items: &[
            Item {
                flags: "-d, --devices LIST",
                text: "0-based devices, for example 0,2. Indexes 0 to 15. At most 8 devices are opened.",
                long: None,
                names: &["d", "devices"],
            },
            Item {
                flags: "--gpu [LIST]",
                text: "0-based devices, for example 0,1,3-5. Indexes 0 to 15. At most 8 are opened. No list uses every device.",
                long: Some(LONG_GPU),
                names: &["gpu"],
            },
            Item {
                flags: "--opencl-platform NAME",
                text: "Use this OpenCL platform and no other. VAIM_OPENCL=0 turns the OpenCL probe off.",
                long: Some(LONG_OPENCL),
                names: &["opencl-platform"],
            },
            Item {
                flags: "--opencl-mode MODE",
                text: "OpenCL kernel: single, lanes, or sparse. Unset tunes each GPU.",
                long: Some(LONG_OPENCL_MODE),
                names: &["opencl-mode"],
            },
            Item {
                flags: "--opencl-bench",
                text: "With an explicit mode, time each kernel that matched the CPU, then mine with it. Any VAIM_OPENCL_BENCH value does that when this flag is unset.",
                long: None,
                names: &["opencl-bench"],
            },
            Item {
                flags: "--opencl-batch COUNT",
                text: "GPU launch size, a power of two from 65536 to 2097152. Default is 131072.",
                long: Some(LONG_OPENCL_BATCH),
                names: &["opencl-batch"],
            },
            Item {
                flags: "-n, --ndevs",
                text: "Print OpenCL devices and exit.",
                long: None,
                names: &["n", "ndevs"],
            },
        ],
    },
    Group {
        title: "Thermal",
        items: &[
            Item {
                flags: "--max-cpu-temp C",
                text: "Pause CPU workers above this temperature. 0 leaves the limit off.",
                long: Some(LONG_THERMAL),
                names: &["max-cpu-temp"],
            },
            Item {
                flags: "--max-gpu-temp C",
                text: "Pause a GPU above this temperature. 0 leaves the limit off.",
                long: Some(LONG_THERMAL),
                names: &["max-gpu-temp"],
            },
            Item {
                flags: "--temp-resume-margin C",
                text: "Resume this many degrees below the limit. Default 10. Must be below a limit that is on.",
                long: Some(LONG_THERMAL),
                names: &["temp-resume-margin"],
            },
        ],
    },
    Group {
        title: "API",
        items: &[
            Item {
                flags: "-b, --api-bind ADDR",
                text: "Control socket. Off by default. 0 disables.",
                long: None,
                names: &["b", "api-bind"],
            },
            Item {
                flags: "--api-allow LIST",
                text: "Hosts that may connect. A bare address or W: may change the miner. R: reads. The longest prefix wins. With no list, loopback is read-only.",
                long: Some(LONG_ALLOW),
                names: &["api-allow"],
            },
        ],
    },
    Group {
        title: "Connection",
        items: &[
            Item {
                flags: "--clean-on-prevhash",
                text: "New work only when the previous block hash changes.",
                long: Some(LONG_CLEAN),
                names: &["clean-on-prevhash"],
            },
            Item {
                flags: "--ssl, --tls",
                text: "Force TLS on every pool, including a config file and the default pools. The pool certificate is not checked.",
                long: None,
                names: &["ssl", "tls"],
            },
            Item {
                flags: "-x, --proxy URL",
                text: "SOCKS5 proxy. socks5://host:port, socks5h://host:port, or host:port.",
                long: Some(LONG_PROXY),
                names: &["x", "proxy"],
            },
            Item {
                flags: "--trust-pool",
                text: "Follow a pool client.reconnect host and port. The wallet and password are sent to the new host. Off by default.",
                long: Some(LONG_TRUST),
                names: &["trust-pool"],
            },
            Item {
                flags: "-r, --retries N",
                text: "Nth failed connect stops or switches. 0 stops on the first, -1 keeps trying.",
                long: Some(LONG_RETRIES),
                names: &["r", "retries"],
            },
            Item {
                flags: "-R, --retry-pause SEC",
                text: "Seconds to pause between failed connects.",
                long: None,
                names: &["R", "retry-pause"],
            },
            Item {
                flags: "-T, --timeout SEC",
                text: "Seconds to wait for a connection. At least 1.",
                long: None,
                names: &["T", "timeout"],
            },
            Item {
                flags: "--time-limit SEC",
                text: "Exit after this many seconds.",
                long: None,
                names: &["time-limit"],
            },
            Item {
                flags: "--shares-limit N",
                text: "Exit after this many accepted and rejected shares.",
                long: None,
                names: &["shares-limit"],
            },
            Item {
                flags: "--submit-stale",
                text: "Submit a share after its job has changed.",
                long: None,
                names: &["submit-stale"],
            },
            Item {
                flags: "--no-extranonce",
                text: "Do not subscribe for an extra nonce.",
                long: None,
                names: &["no-extranonce"],
            },
            Item {
                flags: "--ping",
                text: "Send mining.ping after 30s of silence.",
                long: None,
                names: &["ping"],
            },
            Item {
                flags: "--keep-alive",
                text: "Send keepalived after 30s of silence.",
                long: None,
                names: &["keep-alive"],
            },
        ],
    },
    Group {
        title: "Output",
        items: &[
            Item {
                flags: "-q, --quiet",
                text: "Hide per-device status lines.",
                long: None,
                names: &["q", "quiet"],
            },
            Item {
                flags: "-D, --debug",
                text: "Log pool messages.",
                long: None,
                names: &["D", "debug"],
            },
            Item {
                flags: "-P, --protocol-dump",
                text: "Log pool messages.",
                long: None,
                names: &["P", "protocol-dump"],
            },
            Item {
                flags: "-B, --background [LOG]",
                text: "Detach from the terminal.",
                long: Some(LONG_BACKGROUND),
                names: &["B", "background"],
            },
            Item {
                flags: "--no-color",
                text: "Plain console text.",
                long: None,
                names: &["no-color"],
            },
            Item {
                flags: "--solver",
                text: "Read jobs on stdin and write shares on stdout.",
                long: None,
                names: &["solver"],
            },
            Item {
                flags: "-V, --version",
                text: "Print the version and exit.",
                long: None,
                names: &["V", "version"],
            },
            Item {
                flags: "--completions SHELL",
                text: "Print bash completion, or install it for this user on Linux.",
                long: Some(LONG_COMPLETIONS),
                names: &["completions"],
            },
            Item {
                flags: "-h, --help",
                text: "Show this help. vaim --help OPTION prints one flag.",
                long: None,
                names: &["h", "help"],
            },
        ],
    },
    Group {
        title: "Compatibility",
        items: &[
            Item {
                flags: "--no-longpoll",
                text: "Accepted and ignored.",
                long: None,
                names: &["no-longpoll"],
            },
            Item {
                flags: "--no-gbt",
                text: "Accepted and ignored.",
                long: None,
                names: &["no-gbt"],
            },
            Item {
                flags: "--benchmark",
                text: "Accepted and ignored.",
                long: None,
                names: &["benchmark"],
            },
            Item {
                flags: "--hide-diff",
                text: "Accepted and ignored.",
                long: None,
                names: &["hide-diff"],
            },
            Item {
                flags: "--show-diff",
                text: "Accepted and ignored.",
                long: None,
                names: &["show-diff"],
            },
            Item {
                flags: "--syslog",
                text: "Accepted and ignored.",
                long: None,
                names: &["syslog"],
            },
            Item {
                flags: "-i, --intensity N",
                text: "Accepted and ignored.",
                long: None,
                names: &["i", "intensity"],
            },
            Item {
                flags: "-f, --diff-factor N",
                text: "Accepted and ignored.",
                long: None,
                names: &["f", "diff-factor"],
            },
            Item {
                flags: "-m, --diff-multiplier N",
                text: "Accepted and ignored.",
                long: None,
                names: &["m", "diff-multiplier"],
            },
            Item {
                flags: "-s, --scantime N",
                text: "Accepted and ignored.",
                long: None,
                names: &["s", "scantime"],
            },
            Item {
                flags: "-N, --statsavg N",
                text: "Accepted and ignored.",
                long: None,
                names: &["N", "statsavg"],
            },
            Item {
                flags: "-l, --lookup-gap N",
                text: "Accepted and ignored.",
                long: None,
                names: &["l", "lookup-gap"],
            },
            Item {
                flags: "-L, --launch-config N",
                text: "Accepted and ignored.",
                long: None,
                names: &["L", "launch-config"],
            },
            Item {
                flags: "--cuda-schedule N",
                text: "Accepted and ignored.",
                long: None,
                names: &["cuda-schedule"],
            },
            Item {
                flags: "--cpu-affinity N",
                text: "Accepted and ignored.",
                long: None,
                names: &["cpu-affinity"],
            },
            Item {
                flags: "--max-temp N",
                text: "Accepted and ignored.",
                long: None,
                names: &["max-temp"],
            },
            Item {
                flags: "--max-diff N",
                text: "Accepted and ignored.",
                long: None,
                names: &["max-diff"],
            },
            Item {
                flags: "--max-rate N",
                text: "Accepted and ignored.",
                long: None,
                names: &["max-rate"],
            },
            Item {
                flags: "--max-log-rate N",
                text: "Accepted and ignored.",
                long: None,
                names: &["max-log-rate"],
            },
            Item {
                flags: "--plimit N",
                text: "Accepted and ignored.",
                long: None,
                names: &["plimit"],
            },
            Item {
                flags: "--tlimit N",
                text: "Accepted and ignored.",
                long: None,
                names: &["tlimit"],
            },
            Item {
                flags: "--led N",
                text: "Accepted and ignored.",
                long: None,
                names: &["led"],
            },
            Item {
                flags: "--clocks N",
                text: "Accepted and ignored.",
                long: None,
                names: &["clocks"],
            },
            Item {
                flags: "--pstate N",
                text: "Accepted and ignored.",
                long: None,
                names: &["pstate"],
            },
            Item {
                flags: "--vote N",
                text: "Accepted and ignored.",
                long: None,
                names: &["vote"],
            },
            Item {
                flags: "--resume N",
                text: "Accepted and ignored.",
                long: None,
                names: &["resume"],
            },
            Item {
                flags: "--resume-temp N",
                text: "Accepted and ignored.",
                long: None,
                names: &["resume-temp"],
            },
            Item {
                flags: "--resume-pause N",
                text: "Accepted and ignored.",
                long: None,
                names: &["resume-pause"],
            },
            Item {
                flags: "--api-groups N",
                text: "Accepted and ignored.",
                long: None,
                names: &["api-groups"],
            },
            Item {
                flags: "--api-description N",
                text: "Accepted and ignored.",
                long: None,
                names: &["api-description"],
            },
            Item {
                flags: "--api-mcast N",
                text: "Accepted and ignored.",
                long: None,
                names: &["api-mcast"],
            },
        ],
    },
];

const INDENT: usize = 2;
const GAP: usize = 2;

/// Print full help, or one flag when `topic` is set.
pub fn print(topic: Option<&str>) -> Result<(), Error> {
    let color = help_color();
    if color {
        crate::log::enable_console_color();
    }
    let width = terminal_width();
    let text = match topic {
        Some(topic) => render_topic(topic, color, width)?,
        None => render_all(color, width),
    };
    let mut out = io::stdout().lock();
    writeln!(out, "{text}").map_err(|err| log_fail(&err.to_string()))?;
    Ok(())
}

fn help_color() -> bool {
    if std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty()) {
        return false;
    }
    crate::log::color_enabled() && io::stdout().is_terminal()
}

fn log_fail(message: &str) -> Error {
    Error::config(message)
}

fn render_all(color: bool, width: usize) -> String {
    let (desc_col, stacked) = columns(width);
    let mut lines = Vec::new();
    lines.extend(wrap_line(
        &format!("vaim {}", env!("CARGO_PKG_VERSION")),
        width,
    ));
    lines.extend(wrap_line(
        "Usage: vaim -o URL -u WALLET.worker [options]",
        width,
    ));
    for group in GROUPS {
        lines.push(String::new());
        lines.push(paint_heading(group.title, color));
        for item in group.items {
            lines.extend(item_lines(
                item,
                shown_text(item),
                desc_col,
                width,
                color,
                stacked,
            ));
        }
    }
    lines.push(String::new());
    lines.extend(wrap_line("vaim --help OPTION prints one flag.", width));
    lines.extend(wrap_line(
        "With no -c and no -o, config.json is used, then the file ccminer.conf when it is present.",
        width,
    ));
    lines.join("\n")
}

fn render_topic(topic: &str, color: bool, width: usize) -> Result<String, Error> {
    let name = topic.trim().trim_start_matches('-');
    let item = find_item(name)
        .ok_or_else(|| log_fail(&format!("Unknown help topic={topic}; run vaim --help")))?;
    let (desc_col, stacked) = columns(width);
    let body = item.long.unwrap_or_else(|| shown_text(item));
    let mut lines = item_lines(item, body, desc_col, width, color, stacked);
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    Ok(lines.join("\n"))
}

fn find_item(name: &str) -> Option<&'static Item> {
    GROUPS
        .iter()
        .flat_map(|group| group.items)
        .find(|item| item.names.contains(&name))
}

fn columns(width: usize) -> (usize, bool) {
    let flag_w = GROUPS
        .iter()
        .flat_map(|group| group.items)
        .map(|item| item.flags.len())
        .max()
        .unwrap_or(0);
    let desc_col = INDENT + flag_w + GAP;
    let stacked = desc_col + 16 > width;
    if stacked {
        (INDENT + 2, true)
    } else {
        (desc_col, false)
    }
}

fn item_lines(
    item: &Item,
    text: &str,
    desc_col: usize,
    width: usize,
    color: bool,
    stacked: bool,
) -> Vec<String> {
    let desc_width = width.saturating_sub(desc_col).max(1);
    let wrapped = wrap_text(text, desc_width);
    let mut lines = Vec::new();
    if stacked {
        lines.push(format!(
            "{}{}",
            " ".repeat(INDENT),
            paint_flag(item.flags, color)
        ));
        for line in wrapped {
            lines.push(format!("{}{line}", " ".repeat(desc_col)));
        }
        return lines;
    }
    let gap = desc_col - INDENT - item.flags.len();
    for (index, line) in wrapped.into_iter().enumerate() {
        if index == 0 {
            lines.push(format!(
                "{}{}{}{line}",
                " ".repeat(INDENT),
                paint_flag(item.flags, color),
                " ".repeat(gap),
            ));
        } else {
            lines.push(format!("{}{line}", " ".repeat(desc_col)));
        }
    }
    lines
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for (index, para) in text.split('\n').enumerate() {
        if index > 0 && para.is_empty() {
            lines.push(String::new());
            continue;
        }
        lines.extend(wrap_line(para, width));
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn wrap_line(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        if current.is_empty() {
            current.push_str(word);
            continue;
        }
        if current.len() + 1 + word.len() <= width {
            current.push(' ');
            current.push_str(word);
        } else {
            lines.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn paint_heading(title: &str, color: bool) -> String {
    if color {
        format!("\u{1b}[1m{title}\u{1b}[0m")
    } else {
        title.to_string()
    }
}

fn paint_flag(flags: &str, color: bool) -> String {
    if !color {
        return flags.to_string();
    }
    let mut out = String::new();
    for (index, token) in flags.split(' ').enumerate() {
        if index > 0 {
            out.push(' ');
        }
        if let Some(name) = token.strip_suffix(',') {
            out.push_str(&format!("\u{1b}[36m{name}\u{1b}[0m,"));
        } else if token.starts_with('-') {
            out.push_str(&format!("\u{1b}[36m{token}\u{1b}[0m"));
        } else {
            out.push_str(token);
        }
    }
    out
}

/// Columns of the terminal, or 80 when the width is unknown.
fn terminal_width() -> usize {
    window_columns()
        .filter(|cols| *cols > 0)
        .or_else(columns_env)
        .unwrap_or(80)
}

fn columns_env() -> Option<usize> {
    let raw = std::env::var("COLUMNS").ok()?;
    let cols = raw.trim().parse::<usize>().ok()?;
    (cols > 0).then_some(cols)
}

#[cfg(unix)]
fn window_columns() -> Option<usize> {
    #[repr(C)]
    struct Winsize {
        ws_row: u16,
        ws_col: u16,
        ws_xpixel: u16,
        ws_ypixel: u16,
    }
    let mut size = Winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: size is a local Winsize. TIOCGWINSZ writes that struct for stdout.
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut size) };
    if rc == -1 || size.ws_col == 0 {
        None
    } else {
        Some(usize::from(size.ws_col))
    }
}

#[cfg(windows)]
fn window_columns() -> Option<usize> {
    #[repr(C)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }
    #[repr(C)]
    struct Info {
        size: Coord,
        cursor: Coord,
        attrs: u16,
        window: SmallRect,
        max_size: Coord,
    }
    // SAFETY: kernel32 console query. The handle is checked before use.
    // info is a local Info and stays alive for the call.
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(id: u32) -> *mut std::ffi::c_void;
            fn GetConsoleScreenBufferInfo(handle: *mut std::ffi::c_void, info: *mut Info) -> i32;
        }
        let handle = GetStdHandle(0xFFFF_FFF5);
        if handle.is_null() || handle == (-1isize as *mut std::ffi::c_void) {
            return None;
        }
        let mut info = Info {
            size: Coord { x: 0, y: 0 },
            cursor: Coord { x: 0, y: 0 },
            attrs: 0,
            window: SmallRect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            max_size: Coord { x: 0, y: 0 },
        };
        if GetConsoleScreenBufferInfo(handle, &mut info) == 0 {
            return None;
        }
        let cols = i32::from(info.window.right) - i32::from(info.window.left) + 1;
        if cols > 0 {
            Some(cols as usize)
        } else {
            None
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn window_columns() -> Option<usize> {
    None
}

/// Bash completion built from the help flag table.
pub(crate) fn bash_completion_script(shells: &str) -> String {
    let options = flag_words().join(" ");
    let mut script = String::new();
    script.push_str("# bash completion for vaim\n");
    script.push_str("_vaim() {\n");
    script.push_str("    local cur prev\n");
    script.push_str("    COMPREPLY=()\n");
    script.push_str("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n");
    script.push_str("    prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n");
    script.push_str("    case \"${prev}\" in\n");
    let mode_words = crate::hash::mode_words();
    push_words(&mut script, "--mode", &mode_words);
    push_words(&mut script, "--opencl-mode", "single lanes sparse");
    push_words(&mut script, "--cpu-priority", "0 1 2 3 4 5");
    push_words(&mut script, "--completions", shells);
    push_files(&mut script, "-c|--config", None);
    push_files(&mut script, "-B|--background", Some("default"));
    script.push_str("    esac\n");
    script.push_str("    if [[ \"${cur}\" == -* ]]; then\n");
    script.push_str("        COMPREPLY=( $(compgen -W \"");
    script.push_str(&options);
    script.push_str("\" -- \"${cur}\") )\n");
    script.push_str("        return 0\n");
    script.push_str("    fi\n");
    script.push_str("}\n");
    script.push_str("complete -F _vaim vaim");
    script
}

fn push_words(script: &mut String, pattern: &str, words: &str) {
    script.push_str("        ");
    script.push_str(pattern);
    script.push_str(")\n");
    script.push_str("            COMPREPLY=( $(compgen -W \"");
    script.push_str(words);
    script.push_str("\" -- \"${cur}\") )\n");
    script.push_str("            return 0\n");
    script.push_str("            ;;\n");
}

fn push_files(script: &mut String, pattern: &str, words: Option<&str>) {
    script.push_str("        ");
    script.push_str(pattern);
    script.push_str(")\n");
    script.push_str("            COMPREPLY=( $(compgen ");
    if let Some(words) = words {
        script.push_str("-W \"");
        script.push_str(words);
        script.push_str("\" ");
    }
    script.push_str("-f -- \"${cur}\") )\n");
    script.push_str("            return 0\n");
    script.push_str("            ;;\n");
}

fn flag_words() -> Vec<&'static str> {
    let mut words = Vec::new();
    for group in GROUPS {
        for item in group.items {
            for part in item.flags.split(',') {
                let Some(token) = part.split_whitespace().next() else {
                    continue;
                };
                if token.starts_with('-') && !words.contains(&token) {
                    words.push(token);
                }
            }
        }
    }
    words
}
