# vaim

**vaim** is a VerusHash 2.3 Stratum miner for Linux and Windows.

- x86_64 CPU (optimized)
- aarch64 CPU (experimental)
- OpenCL GPU (experimental)

## Features

- **Mining:** CPU, OpenCL, or both. CPU lanes are tuned on startup.
- **Stratum:** TCP or TLS, multi-pool failover, and a SOCKS5 proxy. Pool TLS does not verify pool certificates.
- **Config:** A JSON file, or a URL to a config file, overridden by CLI flags.
- **Control socket:** Off unless `-b` or `api-bind` is set (for example `127.0.0.1:4068`). `0` disables it. Loopback has no password and accepts any local user. A non-loopback bind needs `api-allow`.
- **Thermals (Linux):** Temperature, fan, and power. `--max-cpu-temp` and `--max-gpu-temp` pause hot workers until the temperature drops by `--temp-resume-margin` (default `10°C`).

## Quick Start

Pass a pool (`-o`) and wallet (`-u`), then select CPU threads, GPUs, or both:

- **CPU only:**
  ```bash
  vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu 4
  ```
- **Specific GPUs (0-based index; list with `vaim -n`):**
  ```bash
  vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --gpu 0,1
  ```
- **CPU + GPU together:**
  ```bash
  vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu 4 --gpu 0,1
  ```

> **Note:** If neither `-o`/`-u` nor a local `config.json`/`ccminer.conf` is provided, `vaim` mines on built-in default pools to the Verus Coin Foundation wallet. Run `vaim --help` for all CLI flags and check `config.json.example` for config keys.

## Building from Source

### Prerequisites (Ubuntu 26.04)

1. **Rust 1.87+ (`rustup`):**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   ```
2. **Base build tools:**
   ```bash
   sudo apt update && sudo apt install -y build-essential
   ```
3. **Optional cross-compilation toolchains:**
   - **Windows (`--windows`, `x86_64-pc-windows-gnu`):**
     ```bash
     rustup target add x86_64-pc-windows-gnu
     sudo apt install -y g++-mingw-w64-x86-64 zip
     ```
   - **Linux ARM64 (`--aarch64`, `aarch64-unknown-linux-gnu` — requires `clang` 11+):**
     ```bash
     rustup target add aarch64-unknown-linux-gnu
     sudo apt install -y gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross clang
     ```
   - **Older glibc (`--glibc`, default `2.23`, minimum `2.17`):** Install upstream zig 0.17.1 on `PATH` from [ziglang.org/download](https://ziglang.org/download/) (Ubuntu's `apt` `zig` package is not used for `--glibc`) and run `cargo install --locked cargo-zigbuild`.

### Build Commands

`./build.sh` outputs binaries and release archives to `target/dist`, detects local CPU features, and bundles Windows MinGW runtime DLLs. See the top of `build.sh` for CPU overrides (`--avx`, `--no-avx`, `--avx512`, `--lanes`, etc.).

```bash
# Local machine, CPU only
./build.sh

# OpenCL GPU support
./build.sh --opencl

# OpenCL + aarch64 + Windows release archives
./build.sh --opencl --aarch64 --windows

# Older glibc target
./build.sh --glibc
```

- **Linux archives:** `vaim-<version>-<arch>-linux-gnu-<glibc>.tar.gz` (`-v3` on `x86_64` `--glibc` builds; `-native` on local `x86_64` builds).
- **Windows archives:** `vaim-<version>-x86_64-v3-pc-windows-gnu.zip`.

## License

Copyright (C) 2026 hellcatz

`vaim` is licensed under the **MIT License**. See `LICENSE` for license terms and `THIRD_PARTY_NOTICES` for third-party components and source availability.
