# vaim

VerusHash 2.3 Stratum miner for Linux and Windows. Supports x86_64 CPU, aarch64, and OpenCL.

## Quick start

```bash
# CPU
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu 4

# GPUs
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --gpu 0,1

# CPU and GPU
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu --gpu
```

If you don't specify a pool and there is no `config.json` or `ccminer.conf` next to the vaim binary, vaim mines to the Verus Coin Foundation wallet on its built-in pools. TLS pool connections are encrypted, but the pool's certificate is not verified.

`vaim -n` lists GPUs. Flags are in `vaim --help`. Config keys are in `config.json.example`.

## Build

Ubuntu 26.04. Rust 1.101 or newer, installed through rustup.

```bash
sudo apt install -y rustup
rustup default stable
rustup update stable
sudo apt install -y build-essential clang ocl-icd-opencl-dev
```

Optional:

```bash
# --windows
rustup target add x86_64-pc-windows-gnu
sudo apt install -y g++-mingw-w64-x86-64 zip

# --aarch64
rustup target add aarch64-unknown-linux-gnu
sudo apt install -y gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross clang
```

```bash
./build.sh
./build.sh --opencl
./build.sh --opencl --aarch64 --windows
./build.sh --glibc
```
`--glibc` builds a portable Linux binary for systems with an older glibc (x86-64-v3 on x86_64). Requires zig 0.14.1+ and cargo-zigbuild.

```bash
sudo apt install zig
cargo install cargo-zigbuild
source "$HOME/.cargo/env"
```

Release archives are written to `target/dist`.

## License

See `LICENSE` for the MIT text. See `THIRD_PARTY_NOTICES` for the Apache-2.0 text and the notices for vendored code, dependencies, and runtime libraries.
