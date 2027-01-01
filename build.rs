// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

include!("build/cxx_includes.rs");

fn main() {
    // A compiler value with a newline becomes a second cargo instruction, and
    // the cc crate splits the value on whitespace into extra arguments.
    sanitize_compiler_env();
    println!("cargo:rerun-if-changed=build/cxx_includes.rs");
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let native = manifest.join("native");
    let crypto = native.join("crypto");
    if !crypto.join("verus_hash.cpp").is_file() {
        panic!("VerusHash sources are missing from {}", crypto.display());
    }

    // Haraka is C. Compiling it as C++ mangles load_constants and haraka512,
    // which the C++ hasher calls with C linkage. Link the C archives after
    // the C++ archives so those references resolve.
    // ENABLE_VERUS_ISA is the spec switch for the AES path. Both C++ archives
    // include the same header, so both must see the same define.
    // The lanes header always exists. The OpenCL source header exists only
    // when the opencl feature compiles the OpenCL host units.
    let opencl = std::env::var_os("CARGO_FEATURE_OPENCL").is_some();
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // The Rust list buffer is this header's product. A CPU build checks
    // it too, so the sides stay together without compiling the OpenCL objects.
    emit_opencl_list_bytes(&out_dir, &native.join("opencl_hash.h"));
    if opencl {
        embed_cl_sources(
            &out_dir,
            &[
                native.join("verus_opencl.cl"),
                native.join("opencl_cases.cl"),
                native.join("opencl_single.cl"),
                native.join("opencl_lanes.cl"),
                native.join("opencl_sparse.cl"),
            ],
            "kVerusOpenCl",
            "verus_opencl_source.h",
        );
    }
    // The header has to exist before hash_abi.cpp is compiled.
    // Lanes stays out when this build turns it off. A portable build also
    // leaves out the AES objects.
    let aes = aes_enabled();
    let lanes = lanes_enabled(aes);
    write_lanes_header(&out_dir, lanes, aes);
    println!("cargo:rustc-check-cfg=cfg(vaim_has_aes)");
    println!("cargo:rustc-check-cfg=cfg(vaim_has_lanes)");
    if aes {
        println!("cargo:rustc-cfg=vaim_has_aes");
    }
    if lanes {
        println!("cargo:rustc-cfg=vaim_has_lanes");
    }
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());
    println!("cargo:rustc-env=VAIM_BUILD_TARGET={target}");

    // Separate archives: one cc::Build applies the same warning flags to
    // every file, and native/crypto must stay on -w.
    let mut own = cc::Build::new();
    own.cpp(true).std("c++14").file("native/hash_abi.cpp");
    if aes {
        own.define("ENABLE_VERUS_ISA", None);
        own.file("native/cpu_single.cpp");
        // The folded 0x14/0x18 bodies stay in their own object. Compiling
        // them next to single_clhash moves the A72 schedule.
        if target_arch() == "aarch64" {
            own.file("native/cpu_single_a53.cpp");
            // The two-nonce A72 walk stays in its own object for the same reason.
            own.file("native/cpu_single_a72.cpp");
        }
        if lanes {
            own.file("native/cpu_lanes.cpp");
        }
    }
    if opencl {
        own.file("native/opencl_loader.cpp");
        own.file("native/opencl_build.cpp");
        own.file("native/opencl_runtime.cpp");
        own.file("native/build_watch.cpp");
    }
    if aes {
        simd_flags(&mut own, &native, &crypto, true, true);
    } else {
        scalar_flags(&mut own, &native, &crypto, true, true);
    }
    own.include(&out_dir);
    own.compile("vaim_abi");

    let mut optimized = cc::Build::new();
    optimized.cpp(true).std("c++14");
    if aes {
        optimized.define("ENABLE_VERUS_ISA", None);
    }
    optimized.file(crypto.join("verus_hash.cpp"));
    if aes {
        // cpu_stock.cpp includes the vendored clhash source. Do not also
        // compile that file, or the exported clhash symbols are defined twice.
        optimized.file(native.join("cpu_stock.cpp"));
        simd_flags(&mut optimized, &native, &crypto, false, true);
    } else {
        scalar_flags(&mut optimized, &native, &crypto, false, true);
    }
    optimized.include(&out_dir);
    optimized.compile("vaim_hash");

    let mut portable = cc::Build::new();
    portable
        .cpp(true)
        .std("c++14")
        .define("ENABLE_VERUS_ISA", None)
        .file(crypto.join("verus_clhash_portable.cpp"));
    scalar_flags(&mut portable, &native, &crypto, false, true);
    portable.compile("vaim_hash_port");

    if aes {
        let mut haraka_fast = cc::Build::new();
        haraka_fast.file(native.join("haraka_fast.c"));
        simd_flags(&mut haraka_fast, &native, &crypto, true, false);
        haraka_fast.compile("vaim_haraka_fast");

        let mut haraka = cc::Build::new();
        haraka.file(crypto.join("haraka.c"));
        simd_flags(&mut haraka, &native, &crypto, false, false);
        haraka.compile("vaim_haraka");
    }

    let mut haraka_port = cc::Build::new();
    haraka_port.file(crypto.join("haraka_portable.c"));
    scalar_flags(&mut haraka_port, &native, &crypto, false, false);
    haraka_port.compile("vaim_haraka_port");

    // Baseline object. Its constructor runs before any v3 static init.
    // aarch64 does not get this check.
    compile_cpu_check(&native, aes);

    println!("cargo:rerun-if-env-changed=VAIM_AARCH64_CLANG");
    println!("cargo:rerun-if-env-changed=VAIM_GLIBC");
    println!("cargo:rerun-if-env-changed=VAIM_CPU_LEVEL");
    println!("cargo:rerun-if-env-changed=VAIM_AES");
    println!("cargo:rerun-if-env-changed=VAIM_AVX");
    println!("cargo:rerun-if-env-changed=VAIM_BMI2");
    println!("cargo:rerun-if-env-changed=VAIM_AVX512");
    println!("cargo:rerun-if-env-changed=VAIM_LANES");
    // build.sh remaps native paths through these flags. Without the
    // directive, an incremental release keeps objects that still name
    // the previous directories.
    println!("cargo:rerun-if-env-changed=CFLAGS");
    println!("cargo:rerun-if-env-changed=CXXFLAGS");
    println!("cargo:rerun-if-changed=native/vaim_log.h");
    println!("cargo:rerun-if-changed=native/hash_abi.cpp");
    println!("cargo:rerun-if-changed=native/hash_abi.h");
    println!("cargo:rerun-if-changed=native/cpu_lanes.cpp");
    println!("cargo:rerun-if-changed=native/cpu_lanes.h");
    println!("cargo:rerun-if-changed=native/cpu_single.cpp");
    println!("cargo:rerun-if-changed=native/cpu_single.h");
    println!("cargo:rerun-if-changed=native/cpu_single_helpers.h");
    println!("cargo:rerun-if-changed=native/cpu_single_a53.cpp");
    println!("cargo:rerun-if-changed=native/cpu_single_a53.h");
    println!("cargo:rerun-if-changed=native/cpu_single_a72.cpp");
    println!("cargo:rerun-if-changed=native/cpu_single_a72.h");
    println!("cargo:rerun-if-changed=native/cpu_stock.cpp");
    println!("cargo:rerun-if-changed=native/cpu_stock.h");
    println!("cargo:rerun-if-changed=native/cpu_level.c");
    println!("cargo:rerun-if-changed=native/haraka_fast.c");
    if opencl {
        println!("cargo:rerun-if-changed=native/opencl_loader.cpp");
        println!("cargo:rerun-if-changed=native/opencl_build.cpp");
        println!("cargo:rerun-if-changed=native/opencl_runtime.cpp");
        println!("cargo:rerun-if-changed=native/opencl_internal.h");
        println!("cargo:rerun-if-changed=native/opencl_hash.h");
        println!("cargo:rerun-if-changed=native/build_watch.cpp");
        println!("cargo:rerun-if-changed=native/build_watch.h");
    }
    println!("cargo:rerun-if-changed=native/crypto");
    // Linux loads OpenCL with dlopen. Windows uses LoadLibrary and has no libdl.
    // A CPU-only build does not call dlopen, so it does not link libdl for that.
    if opencl && std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() == Some("linux") {
        println!("cargo:rustc-link-lib=dylib=dl");
    }
    install_third_party_notices(&manifest);
    print_toolchain();
}

fn install_third_party_notices(manifest: &Path) {
    let notices = manifest.join("THIRD_PARTY_NOTICES");
    println!("cargo:rerun-if-changed={}", notices.display());
    if std::env::var("PROFILE").ok().as_deref() != Some("release") {
        return;
    }
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("target"));
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    // A plain cargo build leaves the binary in target/release. --target,
    // including a --glibc host zigbuild, leaves it in target/<triple>/release.
    // TARGET still equals HOST in that second case, so the glibc flag is what
    // tells those two layouts apart.
    let dest_dir = if target == host && !zig_glibc() {
        target_dir.join("release")
    } else {
        target_dir.join(&target).join("release")
    };
    copy_notices(&notices, &dest_dir);
    // The Windows bundle is the exe plus the MinGW DLLs in target/windows.
    if target == "x86_64-pc-windows-gnu" {
        copy_notices(&notices, &target_dir.join("windows"));
    }
}

fn copy_notices(notices: &Path, dest_dir: &Path) {
    std::fs::create_dir_all(dest_dir)
        .unwrap_or_else(|err| panic!("creating {}: {err}", dest_dir.display()));
    let dest = dest_dir.join("THIRD_PARTY_NOTICES");
    std::fs::copy(notices, &dest)
        .unwrap_or_else(|err| panic!("copying notices to {}: {err}", dest.display()));
}

fn emit_opencl_list_bytes(out_dir: &Path, header_path: &Path) {
    println!("cargo:rerun-if-changed={}", header_path.display());
    let header = std::fs::read_to_string(header_path)
        .unwrap_or_else(|err| panic!("reading {}: {err}", header_path.display()));
    let listed = opencl_enum_int(&header, "VAIM_OPENCL_LISTED");
    let row = opencl_enum_int(&header, "VAIM_OPENCL_ROW_BYTES");
    let expr = opencl_enum_expr(&header, "VAIM_OPENCL_LIST_BYTES");
    let product = "VAIM_OPENCL_LISTED * VAIM_OPENCL_ROW_BYTES";
    if expr != product {
        panic!("VAIM_OPENCL_LIST_BYTES is `{expr}`, not `{product}`");
    }
    let bytes = listed
        .checked_mul(row)
        .unwrap_or_else(|| panic!("OpenCL list size overflows: {listed} * {row}"));
    let generated = format!("const OPENCL_LIST_BYTES: usize = {bytes};\n");
    let dest = out_dir.join("opencl_list.rs");
    if std::fs::read_to_string(&dest).ok().as_deref() == Some(generated.as_str()) {
        return;
    }
    std::fs::write(&dest, generated)
        .unwrap_or_else(|err| panic!("writing {}: {err}", dest.display()));
}

fn opencl_assignment<'a>(header: &'a str, name: &str) -> &'a str {
    header
        .lines()
        .find(|line| {
            let trimmed = line.trim();
            trimmed.starts_with(name) && trimmed[name.len()..].trim_start().starts_with('=')
        })
        .unwrap_or_else(|| panic!("{name} is missing from native/opencl_hash.h"))
}

fn opencl_enum_expr(header: &str, name: &str) -> String {
    let line = opencl_assignment(header, name);
    let expr = line
        .split_once('=')
        .unwrap()
        .1
        .trim()
        .trim_end_matches(',')
        .trim();
    expr.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn opencl_enum_int(header: &str, name: &str) -> usize {
    let expr = opencl_enum_expr(header, name);
    expr.parse::<usize>()
        .unwrap_or_else(|_| panic!("{name} is `{expr}`, not an integer"))
}

fn write_lanes_header(out_dir: &Path, lanes: bool, aes: bool) {
    let bit = |on: bool| if on { "1" } else { "0" };
    let header = format!(
        "#pragma once\n// Generated by build.rs.\n#define VAIM_HAS_LANES {lanes}\n#define VAIM_HAS_AES {aes}\n",
        lanes = bit(lanes),
        aes = bit(aes),
    );
    let dest = out_dir.join("vaim_lanes_tune.h");
    if std::fs::read_to_string(&dest).ok().as_deref() == Some(header.as_str()) {
        return;
    }
    std::fs::write(&dest, header).unwrap_or_else(|err| panic!("writing {}: {err}", dest.display()));
}

fn embed_cl_sources(out_dir: &Path, cl_paths: &[PathBuf], symbol: &str, header_name: &str) {
    let mut source = String::new();
    for cl_path in cl_paths {
        println!("cargo:rerun-if-changed={}", cl_path.display());
        let part = std::fs::read_to_string(cl_path)
            .unwrap_or_else(|err| panic!("reading {}: {err}", cl_path.display()));
        if part.contains(")ocl") {
            panic!("{} contains the raw-string delimiter", cl_path.display());
        }
        source.push_str(&part);
        if !part.ends_with('\n') {
            source.push('\n');
        }
    }
    let header = format!("static const char {symbol}[] = R\"ocl(\n{source}\n)ocl\";\n");
    let dest = out_dir.join(header_name);
    std::fs::write(&dest, header).expect("writing embedded OpenCL kernel");
}

fn includes(build: &mut cc::Build, native: &Path, crypto: &Path) {
    // native makes crypto/haraka.h resolve. crypto is an external include, so
    // warnings in those vendored headers stay out of this build. Our files
    // still compile with -Wall -Wextra.
    build.include(native).include_external(crypto);
}

/// x86_64 startup check. Compiled for the baseline even when the hash
/// objects are x86-64-v3, so an older CPU can run it and exit.
fn compile_cpu_check(native: &Path, aes: bool) {
    if target_arch() != "x86_64" {
        return;
    }
    let mut build = cc::Build::new();
    build
        .file(native.join("cpu_level.c"))
        .opt_level(2)
        .flag("-fPIC");
    build.flag("-Wall").flag("-Wextra");
    if zig_glibc() {
        // zig cc treats -march=x86-64 as the unknown CPU x86.
        build.flag("-mcpu=x86_64");
    } else {
        build.flag("-march=x86-64");
        // Keep BMI1, FMA, LZCNT, and MOVBE out. -march=x86-64 already
        // leaves them out; these stop a compiler whose default is higher.
        build
            .flag("-mno-bmi")
            .flag("-mno-fma")
            .flag("-mno-lzcnt")
            .flag("-mno-movbe");
    }
    // Same disables the portable objects already pass to zig cc.
    build
        .flag("-msse2")
        .flag("-mno-sse4")
        .flag("-mno-sse4.1")
        .flag("-mno-sse4.2")
        .flag("-mno-avx")
        .flag("-mno-avx2")
        .flag("-mno-bmi2")
        .flag("-mno-avx512f");
    if cpu_level_v3() && aes {
        build.define("VAIM_CPU_LEVEL_V3", None);
    } else if aes {
        if avx_enabled() {
            build.define("VAIM_NEED_AVX2", None);
        }
        if bmi2_enabled() {
            build.define("VAIM_NEED_BMI2", None);
        }
        if avx512_enabled() {
            build.define("VAIM_NEED_AVX512", None);
        }
    }
    build.compile("vaim_cpu_level");
}

fn target_arch() -> String {
    std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_else(|_| "x86_64".to_string())
}

/// True for a Linux zigbuild (--glibc). zig cc/c++ supplies libc and a
/// static libc++. Windows in the same ./build.sh run must not see this:
/// MinGW rejects zig's -mcpu names.
fn zig_glibc() -> bool {
    if std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() != Some("linux") {
        return false;
    }
    match std::env::var("VAIM_GLIBC") {
        Ok(value) => !value.is_empty(),
        Err(_) => false,
    }
}

/// Set only by ./build.sh on an x86_64 release (Linux --glibc, or Windows).
/// A plain cargo build leaves it unset and keeps the feature flags below.
fn cpu_level_v3() -> bool {
    std::env::var("VAIM_CPU_LEVEL").ok().as_deref() == Some("v3")
}

fn aarch64_cross() -> bool {
    target_arch() == "aarch64" && cross_compile()
}

fn cross_compile() -> bool {
    let host = std::env::var("HOST").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    !host.is_empty() && host != target
}

fn linux_target() -> bool {
    std::env::var("CARGO_CFG_TARGET_OS").ok().as_deref() == Some("linux")
}

fn clang_version_line(path: &Path) -> String {
    let output = std::process::Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|err| {
            panic!(
                "Could not read the clang version from {}: {err}",
                path.display()
            )
        });
    if !output.status.success() {
        panic!("Could not read the clang version from {}", path.display());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().next().unwrap_or("").trim().to_string()
}

fn cross_cxx_include_paths() -> &'static [String] {
    static PATHS: OnceLock<Vec<String>> = OnceLock::new();
    PATHS.get_or_init(|| {
        let verbose = gxx_verbose();
        cxx_include_paths(&verbose).unwrap_or_else(|err| panic!("{err}"))
    })
}

fn gxx_verbose() -> String {
    let output = std::process::Command::new("aarch64-linux-gnu-g++")
        .args(["-E", "-x", "c++", "-v", "-"])
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap_or_else(|err| {
            panic!("Could not read the aarch64 include paths from aarch64-linux-gnu-g++: {err}")
        });
    if !output.status.success() {
        panic!("Could not read the aarch64 include paths from aarch64-linux-gnu-g++.");
    }
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn on_path(names: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for name in names {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Names the cc crate checks for CC or CXX, highest priority first.
fn compiler_env_names(cxx: bool) -> [String; 4] {
    let env = if cxx { "CXX" } else { "CC" };
    let target = std::env::var("TARGET").unwrap_or_default();
    let host = std::env::var("HOST").unwrap_or_default();
    let target_u = target.replace(['-', '.'], "_");
    let kind = if host.is_empty() || host == target {
        "HOST"
    } else {
        "TARGET"
    };
    [
        format!("{env}_{target}"),
        format!("{env}_{target_u}"),
        format!("{kind}_{env}"),
        env.to_string(),
    ]
}

/// The first variable that is set wins. A blank value is not a compiler,
/// and the cc crate does not fall through to a later name.
fn chosen_compiler(names: &[String]) -> Option<String> {
    for name in names {
        let Some(value) = std::env::var_os(name) else {
            continue;
        };
        let text = value.to_string_lossy().trim().to_string();
        if text.is_empty() {
            return None;
        }
        return Some(text);
    }
    None
}

struct ChosenCompilers {
    cc: Option<String>,
    cxx: Option<String>,
}

fn chosen_compilers() -> &'static Mutex<ChosenCompilers> {
    static CHOSEN: OnceLock<Mutex<ChosenCompilers>> = OnceLock::new();
    CHOSEN.get_or_init(|| {
        Mutex::new(ChosenCompilers {
            cc: None,
            cxx: None,
        })
    })
}

fn remember_compiler(cxx: bool, compiler: &str) {
    if !compiler_is_one_token(compiler) {
        return;
    }
    let mut chosen = chosen_compilers()
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let slot = if cxx { &mut chosen.cxx } else { &mut chosen.cc };
    if slot.is_none() {
        *slot = Some(compiler.to_string());
    }
}

fn remember_default_compiler(cxx: bool) {
    let names = compiler_env_names(cxx);
    let fallback = if cxx { "c++" } else { "cc" };
    let compiler = chosen_compiler(&names).unwrap_or_else(|| fallback.to_string());
    remember_compiler(cxx, &compiler);
}

fn compiler_is_clang(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("clang"))
}

fn require_clang_11(path: &Path) {
    let version = clang_version_line(path);
    if let Some(major) = clang_major(&version) {
        if let Some(err) = clang_too_old_message(major) {
            panic!("{err}");
        }
    }
}

fn missing_clang_message() -> String {
    let override_hint = if target_arch() == "aarch64" {
        " Set VAIM_AARCH64_CLANG to the compiler if it is not on PATH."
    } else {
        ""
    };
    format!(
        "Linux hash objects need clang 11 or newer on PATH (clang-21 down to clang-11, or clang). Install clang (sudo apt install clang).{override_hint}"
    )
}

/// Clang for every Linux hash object, native or cross. zig (--glibc) keeps
/// zig c++, and Windows keeps MinGW. A CC or CXX value from the shell wins.
/// cpu_level.c does not come through here. The final link stays on g++.
fn linux_clang_path() -> PathBuf {
    if target_arch() == "aarch64" {
        if let Some(raw) = std::env::var_os("VAIM_AARCH64_CLANG") {
            let path = PathBuf::from(raw);
            if path.is_file() {
                return path;
            }
            panic!("VAIM_AARCH64_CLANG={} is not a file", path.display());
        }
    }
    if let Some(path) = on_path(clang_search_names()) {
        return path;
    }
    panic!("{}", missing_clang_message());
}

/// Returns true when the compiler that will build this object is clang, so
/// the caller can pass LLVM flags. A shell override that is not clang stays
/// in place and gets none of those flags.
fn use_linux_clang(build: &mut cc::Build, cxx: bool) -> bool {
    if !linux_target() || zig_glibc() {
        remember_default_compiler(cxx);
        return false;
    }
    println!("cargo:rerun-if-env-changed=PATH");
    let names = compiler_env_names(cxx);
    for name in &names {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if let Some(chosen) = chosen_compiler(&names) {
        let path = PathBuf::from(&chosen);
        remember_compiler(cxx, &chosen);
        if compiler_is_clang(&path) {
            require_clang_11(&path);
            return true;
        }
        return false;
    }
    let path = linux_clang_path();
    require_clang_11(&path);
    remember_compiler(cxx, &path.display().to_string());
    build.compiler(&path);
    true
}

fn linker_name() -> String {
    let target = std::env::var("TARGET").unwrap_or_default();
    let key = format!(
        "CARGO_TARGET_{}_LINKER",
        target.replace(['-', '.'], "_").to_uppercase()
    );
    println!("cargo:rerun-if-env-changed={key}");
    println!("cargo:rerun-if-env-changed=RUSTC_LINKER");
    for name in [key.as_str(), "RUSTC_LINKER"] {
        if let Ok(value) = std::env::var(name) {
            let value = value.trim();
            if !value.is_empty() {
                return value.to_string();
            }
        }
    }
    // Cargo does not copy target.<triple>.linker into the build script
    // environment. The file is the other place this repo sets it.
    if let Some(linker) = config_linker(&target) {
        return linker;
    }
    "cc".to_string()
}

fn config_linker(target: &str) -> Option<String> {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")?;
    let path = PathBuf::from(manifest).join(".cargo/config.toml");
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).ok()?;
    let header = format!("[target.{target}]");
    let mut in_table = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_table = trimmed == header;
            continue;
        }
        if !in_table {
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            continue;
        };
        if key.trim() != "linker" {
            continue;
        }
        let value = value.trim().trim_matches('"').trim();
        if !value.is_empty() {
            return Some(value.to_string());
        }
    }
    None
}

/// One path, with no whitespace and no control characters.
fn single_compiler_token(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let token = trimmed.split_whitespace().next()?;
    if token.chars().any(|ch| ch.is_control()) {
        return None;
    }
    Some(token.to_string())
}

fn compiler_is_one_token(value: &str) -> bool {
    single_compiler_token(value).as_deref() == Some(value)
}

fn sanitize_compiler_env() {
    for cxx in [false, true] {
        for name in compiler_env_names(cxx) {
            println!("cargo:rerun-if-env-changed={name}");
            let Ok(value) = std::env::var(&name) else {
                continue;
            };
            let replacement = match single_compiler_token(&value) {
                Some(token) if token == value => continue,
                Some(token) => Some(token),
                None => None,
            };
            // SAFETY: the build script is one thread. This runs before any
            // cc::Build reads CC or CXX. The value stored is one path token,
            // or the variable is removed.
            unsafe {
                match replacement {
                    Some(token) => std::env::set_var(&name, token),
                    None => std::env::remove_var(&name),
                }
            }
        }
    }
}

fn print_toolchain() {
    let chosen = chosen_compilers()
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let cc = chosen
        .cc
        .as_deref()
        .filter(|value| compiler_is_one_token(value));
    let cxx = chosen
        .cxx
        .as_deref()
        .filter(|value| compiler_is_one_token(value));
    let Some(compile) = (match (cc, cxx) {
        (Some(cc), Some(cxx)) if cc == cxx => Some(cc.to_string()),
        (Some(cc), Some(cxx)) => Some(format!("c {cc}, c++ {cxx}")),
        (Some(cc), None) => Some(cc.to_string()),
        (None, Some(cxx)) => Some(cxx.to_string()),
        (None, None) => None,
    }) else {
        return;
    };
    let target = std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());
    let kind = if cross_compile() { "cross" } else { "native" };
    println!(
        "cargo:warning=toolchain: {kind} {target}, compile {compile}, link {}",
        linker_name()
    );
}

/// Loop distribution is an LLVM pass, so every aarch64 clang compile asks
/// for it. The header list is only for a cross compile: host clang would
/// otherwise search its own C headers and miss asm/errno.h. A native clang
/// already finds the system headers. Those paths skip GCC's own include
/// directory so clang keeps arm_neon.h. C objects skip libstdc++: its
/// stdatomic.h does not include_next the C header unless __cplusplus is set.
fn aarch64_clang_flags(flags: &mut cc::Build, cxx: bool, using_clang: bool) {
    if !using_clang {
        return;
    }
    flags.flag("-mllvm").flag("-enable-loop-distribute");
    if !aarch64_cross() {
        return;
    }
    flags.flag("--target=aarch64-linux-gnu").flag("-nostdinc++");
    for path in cross_cxx_include_paths() {
        if !cxx && libstdcxx_include(path) {
            continue;
        }
        flags.flag("-isystem").flag(path);
    }
}

fn warn_flags(build: &mut cc::Build, own: bool) -> &mut cc::Build {
    if own {
        build.flag("-Wall").flag("-Wextra")
    } else {
        build.flag("-w")
    }
}

fn simd_flags(build: &mut cc::Build, native: &Path, crypto: &Path, own: bool, cxx: bool) {
    includes(build, native, crypto);
    // SIMD objects build at -O3. Unrolling and omitting the frame pointer
    // apply to GCC, Clang, and MinGW. Scalar objects stay at -O2. A debug
    // or test build would otherwise compile these objects at -O0.
    build.opt_level(3);
    let using_clang = use_linux_clang(build, cxx);
    let flags = warn_flags(build.flag("-fPIC"), own);
    flags.flag("-funroll-loops").flag("-fomit-frame-pointer");
    if target_arch() == "aarch64" {
        // AES and PMULL. The runtime check still refuses this path without them.
        // Scheduling stays generic armv8-a. Alignment applies to g++ and
        // Clang. zig cc treats -march as an LLVM CPU name, so armv8-a+crypto
        // becomes the unknown CPU armv8. generic+crypto is armv8-a plus AES.
        if zig_glibc() {
            flags.flag("-mcpu=generic+crypto");
        } else {
            flags.flag("-march=armv8-a+crypto");
        }
        flags.flag("-pthread").flag("-falign-functions=16");
        aarch64_clang_flags(flags, cxx, using_clang);
    } else {
        // These flags apply only when the AES objects are compiled. The hash
        // sources call AES-NI, PCLMUL, and SSE4.2, so those stay on here.
        // AVX2 is the default so the compiler may widen these loops.
        // VAIM_AVX=0 keeps the objects on SSE. Unset VAIM_AVX stays on AVX2,
        // which is what a plain cargo build does. BMI2 is separate from AVX2:
        // the clhash and lanes loops pick up SHLX when it is on. Unset
        // VAIM_BMI2 stays on.
        // zig cc treats -march as an LLVM CPU name and stops at a hyphen,
        // so -march=x86-64 and -march=x86-64-v3 are both the unknown CPU
        // x86. The zig names are x86_64 and x86_64_v3. AES-NI is not part
        // of x86-64-v3, so -maes stays.
        if cpu_level_v3() {
            if !avx_enabled() || !bmi2_enabled() || avx512_enabled() {
                panic!("VAIM_CPU_LEVEL=v3 needs AVX2 and BMI2, and keeps AVX-512 off");
            }
            if zig_glibc() {
                flags.flag("-mcpu=x86_64_v3");
            } else {
                flags.flag("-march=x86-64-v3");
            }
            flags
                .flag("-mpclmul")
                .flag("-msse2")
                .flag("-msse4.2")
                .flag("-maes")
                .flag("-pthread")
                .flag("-mno-avx512f");
        } else {
            if zig_glibc() {
                flags.flag("-mcpu=x86_64");
            } else {
                flags.flag("-march=x86-64");
            }
            flags
                .flag("-mpclmul")
                .flag("-msse2")
                .flag("-msse4.2")
                .flag("-maes")
                .flag("-pthread");
            if avx_enabled() {
                flags.flag("-mavx2");
            } else {
                flags.flag("-mno-avx").flag("-mno-avx2");
            }
            if bmi2_enabled() {
                flags.flag("-mbmi2");
            } else {
                flags.flag("-mno-bmi2");
            }
            // Unset stays off. These instructions fault on a CPU without AVX-512,
            // so a plain cargo build does not emit them.
            if avx512_enabled() {
                if !avx_enabled() {
                    panic!("VAIM_AVX512=1 needs VAIM_AVX=1");
                }
                flags
                    .flag("-mavx512f")
                    .flag("-mavx512dq")
                    .flag("-mavx512cd")
                    .flag("-mavx512bw")
                    .flag("-mavx512vl");
            } else {
                flags.flag("-mno-avx512f");
            }
        }
    }
}

fn tri_flag(name: &str) -> Option<bool> {
    match std::env::var(name) {
        Err(_) => None,
        Ok(value) if value == "1" => Some(true),
        Ok(value) if value == "0" => Some(false),
        Ok(value) => panic!("{name} must be 0 or 1 (got {value})"),
    }
}

fn aes_enabled() -> bool {
    // Unset keeps the AES objects, which is what a plain cargo build does.
    tri_flag("VAIM_AES").unwrap_or(true)
}

fn avx_enabled() -> bool {
    tri_flag("VAIM_AVX").unwrap_or(true)
}

fn bmi2_enabled() -> bool {
    // Unset keeps BMI2 on the optimized objects. Portable objects never see it.
    tri_flag("VAIM_BMI2").unwrap_or(true)
}

fn avx512_enabled() -> bool {
    // Unset stays off. ./build.sh turns it on only when --avx512 is passed.
    // CPU flags do not. 512-bit ops in this 128-bit hash drop the clock on
    // some CPUs and the measured rate goes down.
    tri_flag("VAIM_AVX512").unwrap_or(false)
}

fn lanes_enabled(aes: bool) -> bool {
    if tri_flag("VAIM_LANES") == Some(true) && !aes {
        panic!("VAIM_LANES=1 needs VAIM_AES=1");
    }
    if !aes {
        return false;
    }
    match tri_flag("VAIM_LANES") {
        Some(on) => on,
        // On x86-64 the lanes objects follow AVX. Without it they stay out.
        None => target_arch() != "x86_64" || avx_enabled(),
    }
}

fn scalar_flags(build: &mut cc::Build, native: &Path, crypto: &Path, own: bool, cxx: bool) {
    includes(build, native, crypto);
    // Stay at -O2. -O3 widens the emulated intrinsics, and these objects are
    // the fallback for CPUs that lack the AES path.
    build.opt_level(2);
    let using_clang = use_linux_clang(build, cxx);
    let flags = warn_flags(build.flag("-fPIC"), own);
    if target_arch() == "aarch64" {
        // NEON only. Crypto instructions stay out of the portable objects.
        // zig cc rejects -march=armv8-a. generic is that baseline.
        if zig_glibc() {
            flags.flag("-mcpu=generic");
        } else {
            flags.flag("-march=armv8-a");
        }
        aarch64_clang_flags(flags, cxx, using_clang);
    } else {
        // No AVX and no BMI2, so the compiler does not rewrite the emulated
        // intrinsics into the instructions they emulate.
        flags
            .flag("-msse2")
            .flag("-mno-sse4")
            .flag("-mno-sse4.1")
            .flag("-mno-sse4.2")
            .flag("-mno-avx")
            .flag("-mno-avx2")
            .flag("-mno-bmi2")
            .flag("-mno-avx512f");
    }
}
