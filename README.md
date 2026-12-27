# vaim

VerusHash 2.3 Stratum miner for Linux and Windows. x86_64 CPU. aarch64 and OpenCL are experimental.

## Quick start

```bash
# CPU
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu 4

# GPUs
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --gpu 0,1

# CPU and GPU
vaim -o stratum+ssl://POOL_HOST:PORT -u WALLET.worker --cpu --gpu
```

`vaim -n` lists GPUs. With no pool and no `config.json` or `ccminer.conf`, vaim mines the built-in pools to the Verus Coin Foundation wallet. Pool TLS does not check the certificate. Flags are in `vaim --help`. Config keys are in `config.json.example`.

## Build

Ubuntu 26.04. Rust 1.87 or newer.

```bash
sudo apt install -y rustup
rustup default stable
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

# --glibc (default 2.23, minimum 2.17)
sudo apt install -y zig
cargo install --locked cargo-zigbuild
source "$HOME/.cargo/env"
```

```bash
./build.sh
./build.sh --opencl
./build.sh --opencl --aarch64 --windows
./build.sh --glibc
```

Archives are written to `target/dist`. CPU flags are at the top of `build.sh`.

## License

MIT. See `LICENSE` and `THIRD_PARTY_NOTICES`.
