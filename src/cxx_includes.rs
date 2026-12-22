// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz

/// Include directories from `g++ -E -x c++ -v`, in search order.
/// GCC's `lib/gcc-cross/<triple>/<ver>/include` and `include-fixed` are
/// skipped so clang keeps its own builtin headers, including `arm_neon.h`.
fn cxx_include_paths(verbose: &str) -> Result<Vec<String>, String> {
    let mut in_list = false;
    let mut paths = Vec::new();
    for line in verbose.lines() {
        if line.contains("#include <...> search starts here:") {
            in_list = true;
            continue;
        }
        if !in_list {
            continue;
        }
        if line.trim_start().starts_with("End of search list.") {
            break;
        }
        let path = line.trim();
        if path.is_empty() || gcc_cross_internal(path) {
            continue;
        }
        paths.push(path.to_string());
    }
    if paths.is_empty() {
        Err("Could not read the aarch64 include paths from aarch64-linux-gnu-g++.".to_string())
    } else {
        Ok(paths)
    }
}

/// True for GCC's compiler-internal dir `lib/gcc-cross/<triple>/<ver>/include`
/// or the same path ending in `include-fixed`. A `..` after `gcc-cross` is the
/// C or C++ library, not that internal dir.
fn gcc_cross_internal(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    let Some(index) = parts.iter().position(|part| *part == "gcc-cross") else {
        return false;
    };
    let rest = &parts[index + 1..];
    rest.len() == 3
        && rest[0] != ".."
        && rest[1] != ".."
        && (rest[2] == "include" || rest[2] == "include-fixed")
}

/// True for a libstdc++ directory (`include/c++` or a directory under it).
/// A C compile must not search these. GCC 15's `stdatomic.h` does not
/// `include_next` the C header unless `_GLIBCXX_CLANG` is set, and that
/// macro is defined only inside `__cplusplus`.
fn libstdcxx_include(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    parts
        .windows(2)
        .any(|pair| pair[0] == "include" && pair[1] == "c++")
}

/// Major version from a `clang --version` line, such as `clang version 10.0.0`.
fn clang_major(version: &str) -> Option<u32> {
    let rest = version.split("clang version ").nth(1)?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Versioned clang names, newest first, then plain `clang`.
/// sse2neon.h rejects clang older than 11, so the oldest versioned name is clang-11.
fn clang_search_names() -> &'static [&'static str] {
    &[
        "clang-21", "clang-20", "clang-19", "clang-18", "clang-17", "clang-16",
        "clang-15", "clang-14", "clang-13", "clang-12", "clang-11", "clang",
    ]
}

/// Install hint when the chosen clang is older than sse2neon.h allows.
fn clang_too_old_message(major: u32) -> Option<String> {
    if major >= 11 {
        return None;
    }
    Some(format!(
        "clang {major} is too old for the aarch64 build. clang 11 or newer is required."
    ))
}
