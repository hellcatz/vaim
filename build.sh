#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026 hellcatz
# Release builds. The default is the host binary only.
# --windows also cross-compiles the Windows archive and fills target/windows
# with vaim.exe and the MinGW runtime that Windows does not ship.
# THIRD_PARTY_NOTICES names the binary package of the two GCC runtime DLLs
# and the Launchpad packages that hold their corresponding source. The build
# fails when the installed package version differs, or when those Launchpad
# URLs are not the GCC and MinGW pages for that version. libwinpthread is a
# different package. Host and aarch64 builds do not pin that runtime.
# --aarch64 also cross-compiles the aarch64 archive. A Linux archive ships
# vaim, config.json.example, LICENSE, and THIRD_PARTY_NOTICES.
# config.json.example is packed beside the binary in every archive.
# config.json is not packed.
# vaim-tune.txt is written at runtime beside the binary and is not packed.
# Cargo's default build is CPU-only. Pass --opencl to compile the device path
# into each archive this run produces.
# A local x86_64 build without --glibc reads CPU flags and names the archive
# vaim-<version>-x86_64-native-linux-gnu-<glibc>.tar.gz. Every core must list
# a feature or that feature stays out. Without AVX the lanes objects are
# left out. Without AES, PCLMUL, and SSSE3 the build is portable only.
# BMI2 is passed to the optimized objects when every core has it. AVX-512
# stays off unless --avx512 is passed. CPU flags do not turn it on: the
# compiler then emits 512-bit ops into the 128-bit hash, and on CPUs that
# downclock for those ops the rate falls. --avx, --no-avx, --bmi2, --no-bmi2,
# --avx512, --no-avx512, --lanes, and --no-lanes override that detection.
# An x86_64 release is x86-64-v3 and does not follow the build machine. That
# is the Linux host build with --glibc, and every Windows build. Optimized
# objects use -march=x86-64-v3 (zig -mcpu=x86_64_v3) with AVX-512 off. The
# archive names are vaim-<version>-x86_64-v3-linux-gnu-<glibc>.tar.gz and
# vaim-<version>-x86_64-v3-pc-windows-gnu.zip. An x86-64-v3 CPU has AVX2,
# BMI1, BMI2, FMA, LZCNT, and MOVBE. --no-avx, --no-bmi2, and --avx512 fail
# on those builds, so a -v3 archive always means that level. --avx, --bmi2,
# --no-avx512, --lanes, and --no-lanes still apply.
# AES and lanes stay on unless one of those overrides changes them.
# --no-avx does not change an aarch64 binary. BMI2 and AVX-512 are x86_64
# flags. cargo build without this script stays on AES, AVX2, BMI2, and
# lanes, leaves AVX-512 off, and is not an x86-64-v3 release.
# An x86_64 v3 binary checks AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE, and OS
# YMM support at startup, before any v3 instruction, and exits if that set
# is missing. The check is compiled for the baseline. A local x86_64 build
# checks the features that build enabled, such as AVX2, BMI2, and
# AVX-512. aarch64 is unchanged. The AES checks in the hash stay.
# Archives are packed under target/dist: tar.gz on Linux, zip on Windows.
# Before packing, vaim-*.tar.gz and vaim-*.zip already in that directory are
# removed. Other files there stay.
# A Linux archive is vaim-<version>-<arch>-linux-gnu-<glibc>.tar.gz, with
# -v3 or -native after the arch on x86_64. aarch64 names have no CPU level.
# The glibc number is the highest strong undefined GLIBC_ symbol in the vaim
# binary. Weak symbols and GLIBCXX_ symbols do not count. --glibc does not
# set the number. Windows archive names do not include it.
# --glibc [VERSION] links the Linux targets for an older glibc. VERSION
# defaults to 2.23. The oldest accepted version is 2.17. That path uses
# cargo-zigbuild and zig 0.14.1 or newer. Ubuntu 26's zig package qualifies.
# Without --glibc the link is unchanged.
# Each release binary is stripped before it is copied or packed. The host
# tool is strip. A cross aarch64 build uses aarch64-linux-gnu-strip, or
# strip when the host is already aarch64. Windows uses
# x86_64-w64-mingw32-strip. That strip also drops .comment and
# .note.gnu.build-id. .comment holds the compiler and linker ids, including
# the LLVM checkout path. The build id is a fingerprint of this link. Neither
# is needed to run. Dynamic symbols stay, so the glibc check can still read
# them. Rust is passed --remap-path-prefix for the repo root and the cargo
# home. C and C++ are passed -ffile-prefix-map for the same two directories.
# The replacements are /src and /cargo.

# Binary package names may differ. The two GCC runtime DLLs still match when
# their binary version, source package, and source version are the same.
mingw_gcc_pins_match() {
    local std_pkg=$1
    local std_ver=$2
    local std_src=$3
    local std_sver=$4
    local gcc_pkg=$5
    local gcc_ver=$6
    local gcc_src=$7
    local gcc_sver=$8
    if [[ $std_ver != "$gcc_ver" || $std_src != "$gcc_src" || $std_sver != "$gcc_sver" ]]; then
        echo "Could not pin the MinGW toolchain version: libstdc++-6.dll is ${std_pkg}=${std_ver} (${std_src} ${std_sver}) and libgcc_s_seh-1.dll is ${gcc_pkg}=${gcc_ver} (${gcc_src} ${gcc_sver})." >&2
        return 1
    fi
}

# The notice names one binary package and version for the two GCC runtime
# DLLs. An apt upgrade has to update that sentence, and the Launchpad lines
# derived from that version, before a Windows build can ship those DLLs.
# A version such as 13.2.0-6ubuntu1+26.1 uses the text before + for the GCC
# page and the text after + for the MinGW page. The GCC major is the leading
# number. Each URL must be on its own line.
mingw_notice_has_url_line() {
    local notices=$1
    local url=$2
    local line trimmed
    while IFS= read -r line || [[ -n $line ]]; do
        trimmed=${line#"${line%%[![:space:]]*}"}
        trimmed=${trimmed%"${trimmed##*[![:space:]]}"}
        if [[ $trimmed == "$url" ]]; then
            return 0
        fi
    done < "$notices"
    return 1
}

mingw_notice_urls_match() {
    local notices=$1
    local ver=$2
    local major gcc_ver mingw_ver gcc_url mingw_url
    if [[ ! $ver =~ ^([0-9]+)\.[0-9.]+-[^+]+\+[^+]+$ ]]; then
        echo "THIRD_PARTY_NOTICES version ${ver} must look like 13.2.0-6ubuntu1+26.1 so the Launchpad source pages can be checked." >&2
        return 1
    fi
    major=${BASH_REMATCH[1]}
    gcc_ver=${ver%%+*}
    mingw_ver=${ver#*+}
    gcc_url="https://launchpad.net/ubuntu/+source/gcc-${major}/${gcc_ver}"
    mingw_url="https://launchpad.net/ubuntu/+source/gcc-mingw-w64/${mingw_ver}"
    if ! mingw_notice_has_url_line "$notices" "$gcc_url"; then
        echo "THIRD_PARTY_NOTICES must link the GCC source for ${ver} on its own line: ${gcc_url}" >&2
        return 1
    fi
    if ! mingw_notice_has_url_line "$notices" "$mingw_url"; then
        echo "THIRD_PARTY_NOTICES must link the MinGW source for ${ver} on its own line: ${mingw_url}" >&2
        return 1
    fi
}

mingw_notice_matches() {
    local notices=$1
    local pkg=$2
    local ver=$3
    local -a hits=()
    local line found_pkg found_ver
    if [[ ! -f $notices ]]; then
        echo "THIRD_PARTY_NOTICES is missing: $notices" >&2
        return 1
    fi
    mapfile -t hits < <(grep -oE 'binary package [A-Za-z0-9.+-]+ version [0-9][A-Za-z0-9.+~:-]*[A-Za-z0-9+~]' "$notices" || true)
    if [[ ${#hits[@]} -ne 1 ]]; then
        echo "THIRD_PARTY_NOTICES must name one MinGW GCC runtime binary package and version." >&2
        return 1
    fi
    line=${hits[0]}
    if [[ ! $line =~ ^binary\ package\ ([A-Za-z0-9.+-]+)\ version\ ([0-9][A-Za-z0-9.+~:-]*[A-Za-z0-9+~])$ ]]; then
        echo "THIRD_PARTY_NOTICES must name one MinGW GCC runtime binary package and version." >&2
        return 1
    fi
    found_pkg=${BASH_REMATCH[1]}
    found_ver=${BASH_REMATCH[2]}
    if [[ $pkg != "$found_pkg" || $ver != "$found_ver" ]]; then
        echo "The installed MinGW runtime ${pkg} is ${ver}, but THIRD_PARTY_NOTICES names ${found_pkg} version ${found_ver}. Update the notice before shipping the Windows build." >&2
        return 1
    fi
    mingw_notice_urls_match "$notices" "$found_ver"
}

# True when dotted version $1 is strictly newer than dotted version $2.
glibc_version_gt() {
    local a=$1
    local b=$2
    local IFS=.
    local -a aa bb
    read -r -a aa <<< "$a"
    read -r -a bb <<< "$b"
    local i n av bv
    n=${#aa[@]}
    if [[ ${#bb[@]} -gt $n ]]; then
        n=${#bb[@]}
    fi
    for ((i = 0; i < n; i++)); do
        av=${aa[$i]:-0}
        bv=${bb[$i]:-0}
        if ((10#$av > 10#$bv)); then
            return 0
        fi
        if ((10#$av < 10#$bv)); then
            return 1
        fi
    done
    return 1
}

# Print a canonical major.minor, or fail. Empty is the caller's default.
glibc_normalize() {
    local ver=$1
    if [[ ! $ver =~ ^([0-9]+)\.([0-9]+)$ ]]; then
        echo "Invalid glibc version: ${ver}. Use a major.minor number such as 2.23." >&2
        return 1
    fi
    local major=${BASH_REMATCH[1]}
    local minor=${BASH_REMATCH[2]}
    if [[ $major =~ ^0[0-9] || $minor =~ ^0[0-9] ]]; then
        echo "Invalid glibc version: ${ver}. Use a major.minor number such as 2.23." >&2
        return 1
    fi
    if ((10#$major < 2 || (10#$major == 2 && 10#$minor < 17))); then
        echo "glibc ${ver} is below 2.17. Rust needs glibc 2.17 or newer." >&2
        return 1
    fi
    printf '%s\n' "$ver"
}

# $1 and $2 are 1 when that tool is on PATH.
zig_tools_message() {
    local have_zig=$1
    local have_zigbuild=$2
    local missing=0
    if [[ $have_zig -eq 0 ]]; then
        echo "zig is not on PATH. Install zig 0.14.1 or newer and put zig on PATH." >&2
        missing=1
    fi
    if [[ $have_zigbuild -eq 0 ]]; then
        echo "cargo-zigbuild is not on PATH. Install it with \`cargo install --locked cargo-zigbuild\`." >&2
        missing=1
    fi
    return "$missing"
}

require_zig_tools() {
    local have_zig=0
    local have_zigbuild=0
    local got
    if command -v zig >/dev/null 2>&1; then
        have_zig=1
    fi
    if command -v cargo-zigbuild >/dev/null 2>&1; then
        have_zigbuild=1
    fi
    zig_tools_message "$have_zig" "$have_zigbuild" || return 1
    got=$(zig version) || {
        echo "zig version failed. Install zig 0.14.1 or newer and put zig on PATH." >&2
        return 1
    }
    got=${got//$'\r'/}
    zig_version_ok "$got"
}

# --glibc accepts zig 0.14.1 and any newer release. Ubuntu 26 ships 0.14.1.
zig_version_ok() {
    local got=$1
    local major minor patch
    if [[ $got =~ ^([0-9]+)\.([0-9]+)\.([0-9]+) ]]; then
        major=${BASH_REMATCH[1]}
        minor=${BASH_REMATCH[2]}
        patch=${BASH_REMATCH[3]}
        if (( 10#$major > 0 || (10#$major == 0 && 10#$minor > 14) || (10#$major == 0 && 10#$minor == 14 && 10#$patch >= 1) )); then
            return 0
        fi
    fi
    echo "zig ${got} is older than 0.14.1. Install zig 0.14.1 or newer and put zig on PATH." >&2
    return 1
}

# A strong undefined symbol has *UND* and no w or W in the flags before it.
# Weak references and defined symbols do not raise the glibc the file needs.
glibc_line_counts() {
    local line=$1
    local before
    [[ $line == *'*UND*'* ]] || return 1
    before=${line%%\*UND\*}
    if [[ $before == *w* || $before == *W* ]]; then
        return 1
    fi
    return 0
}

# stdin is objdump -T text. A newer strong undefined GLIBC version fails.
# Weak and defined GLIBC symbols do not. Any GLIBCXX symbol fails.
glibc_symbol_text_ok() {
    local want=$1
    local label=$2
    local bad=0
    local line ver
    while IFS= read -r line || [[ -n ${line:-} ]]; do
        if [[ $line == *GLIBCXX_* ]]; then
            echo "${label}: GLIBCXX symbol is not allowed: ${line}" >&2
            bad=1
            continue
        fi
        glibc_line_counts "$line" || continue
        if [[ $line =~ GLIBC_([0-9]+(\.[0-9]+)*) ]]; then
            ver=${BASH_REMATCH[1]}
            if glibc_version_gt "$ver" "$want"; then
                local sym=${line##*[[:space:]]}
                echo "${label}: ${sym} needs GLIBC_${ver}, newer than requested glibc ${want}." >&2
                bad=1
            fi
        fi
    done
    if [[ $bad -ne 0 ]]; then
        echo "The build needs a newer glibc or libstdc++ than --glibc ${want} allows." >&2
        return 1
    fi
    echo "glibc ${want} ok: ${label}"
}

# Print one result line. The symbol table stays off the log. A failure
# names each symbol that is too new.
check_glibc_file() {
    local want=$1
    local file=$2
    local dump
    if [[ ! -f $file ]]; then
        echo "Missing ${file} for the glibc symbol check." >&2
        exit 1
    fi
    if ! command -v objdump >/dev/null 2>&1; then
        echo "objdump is not on PATH. Install binutils to check glibc symbols." >&2
        exit 1
    fi
    if ! dump=$(objdump -T "$file"); then
        echo "objdump -T failed for ${file}" >&2
        exit 1
    fi
    printf '%s\n' "$dump" | glibc_symbol_text_ok "$want" "$file"
}

# stdin is objdump -T text. Print the highest strong undefined GLIBC_
# version, or nothing. Weak and defined symbols are skipped, same as the
# --glibc floor.
glibc_max_version_from_text() {
    local best="" line ver
    while IFS= read -r line || [[ -n ${line:-} ]]; do
        glibc_line_counts "$line" || continue
        if [[ $line =~ GLIBC_([0-9]+(\.[0-9]+)*) ]]; then
            ver=${BASH_REMATCH[1]}
            if [[ -z $best ]] || glibc_version_gt "$ver" "$best"; then
                best=$ver
            fi
        fi
    done
    printf '%s\n' "$best"
}

# aarch64 uses the cross objdump, then llvm-objdump. On an aarch64 machine
# the native objdump is the aarch64 one. Other Linux targets use objdump,
# then llvm-objdump.
glibc_objdump_tool() {
    local triple=$1
    local tool=""
    case $triple in
        aarch64-*)
            if command -v aarch64-linux-gnu-objdump >/dev/null 2>&1; then
                tool=aarch64-linux-gnu-objdump
            elif command -v llvm-objdump >/dev/null 2>&1; then
                tool=llvm-objdump
            elif [[ $(uname -m) == aarch64 ]] && command -v objdump >/dev/null 2>&1; then
                tool=objdump
            else
                echo "aarch64 objdump is missing. Install aarch64-linux-gnu-objdump or llvm-objdump." >&2
                return 1
            fi
            ;;
        *-linux-gnu)
            if command -v objdump >/dev/null 2>&1; then
                tool=objdump
            elif command -v llvm-objdump >/dev/null 2>&1; then
                tool=llvm-objdump
            else
                echo "objdump is missing. Install binutils or llvm-objdump." >&2
                return 1
            fi
            ;;
        *)
            echo "No objdump for ${triple}." >&2
            return 1
            ;;
    esac
    printf '%s\n' "$tool"
}

# Print glibcX.Y from every ELF file. The highest strong version wins.
glibc_tag_for_elfs() {
    local triple=$1
    shift
    local tool one dump="" file ver
    tool=$(glibc_objdump_tool "$triple") || return 1
    for file in "$@"; do
        if [[ ! -f $file ]]; then
            echo "Missing ${file} for the glibc archive name." >&2
            return 1
        fi
        if ! one=$("$tool" -T "$file"); then
            echo "${tool} -T failed for ${file}." >&2
            return 1
        fi
        dump+="$one"$'\n'
    done
    ver=$(printf '%s\n' "$dump" | glibc_max_version_from_text)
    if [[ -z $ver ]]; then
        echo "No strong GLIBC version in $*." >&2
        return 1
    fi
    printf 'glibc%s\n' "$ver"
}

# level is v3, native, or empty. Empty leaves the arch unlabeled, which is
# the aarch64 name and the form the archive-name hooks print. The pack path
# passes v3 or native for x86_64 so a release name is never unlabeled.
linux_archive_basename() {
    local version=$1
    local triple=$2
    local glibc=$3
    local level=${4:-}
    local arch=${triple%%-*}
    if [[ -n $level ]]; then
        printf 'vaim-%s-%s-%s-linux-gnu-%s\n' "$version" "$arch" "$level" "$glibc"
    else
        printf 'vaim-%s-%s-linux-gnu-%s\n' "$version" "$arch" "$glibc"
    fi
}

windows_archive_basename() {
    printf 'vaim-%s-x86_64-v3-pc-windows-gnu\n' "$1"
}

# x86_64 with --glibc is v3. A local x86_64 build is native. Other arches
# have no CPU level in the name.
linux_cpu_level() {
    case $1 in
        x86_64-*)
            if [[ -n ${glibc_version:-} ]]; then
                printf v3
            else
                printf native
            fi
            ;;
    esac
}

glibc_archive_basename_for_files() {
    local version=$1
    local triple=$2
    local level=$3
    shift 3
    local tag
    tag=$(glibc_tag_for_elfs "$triple" "$@") || return 1
    linux_archive_basename "$version" "$triple" "${tag#glibc}" "$level"
}

# cc-rs appends --target=<rust-triple>, and a probe can also pass the
# glibc-suffixed form. zig rejects a rust triple. Drop those and keep one
# zig target on a compile. A version or help probe does not get a target.
# Drop only the note that a feature is not recognized for this target.
# Other compiler output stays.
write_run_zig_fn() {
    cat << 'EOF'
run_zig() {
    exec 3>&1
    zig "$@" 2>&1 >&3 | while IFS= read -r line || [[ -n ${line:-} ]]; do
        case $line in
            *'is not a recognized feature for this target (ignoring feature)'*)
                ;;
            *)
                printf '%s\n' "$line" >&2
                ;;
        esac
    done
    exit "${PIPESTATUS[0]}"
}
EOF
}

write_zig_cc_wrapper() {
    local path=$1
    local mode=$2
    local zig_target=$3
    mkdir -p "$(dirname "$path")"
    {
        echo '#!/bin/bash'
        write_run_zig_fn
        cat << EOF
probe=0
compiling=0
skip=0
args=()
for arg in "\$@"; do
    if [[ \$skip -eq 1 ]]; then
        skip=0
        continue
    fi
    case \$arg in
        -c|-E|-S)
            compiling=1
            args+=("\$arg")
            ;;
        --version|-dumpmachine|--help|-V|-v)
            probe=1
            args+=("\$arg")
            ;;
        --target|-target)
            skip=1
            ;;
        --target=*|-target=*)
            ;;
        *)
            args+=("\$arg")
            ;;
    esac
done
if [[ \$probe -eq 1 && \$compiling -eq 0 ]]; then
    run_zig ${mode} "\${args[@]}"
fi
# zig defines NDEBUG for -O2 and above. gcc and clang do not, and the
# vendored hash headers refuse a build without assertions.
run_zig ${mode} -target ${zig_target} "\${args[@]}" -UNDEBUG
EOF
    } > "$path"
    chmod +x "$path"
}

# Version prefixed on this cargo command, or empty. Only a Linux gnu
# zigbuild gets it. Windows in the same run keeps MinGW -march.
vaim_glibc_for_target() {
    local triple=$1
    if [[ -z ${glibc_version:-} ]]; then
        printf '\n'
        return 0
    fi
    case $triple in
        *-linux-gnu)
            printf '%s\n' "$glibc_version"
            ;;
        *)
            printf '\n'
            ;;
    esac
}

# One line, no banner. The short name is the Targets: word (host, aarch64,
# windows), not a guess from the triple: an aarch64 machine is still "host".
announce_build() {
    printf 'Building %s (%s)\n' "$1" "$2"
}

# The same clang search build.rs uses. Newest versioned name, then clang.
find_clang() {
    local name
    for name in clang-21 clang-20 clang-19 clang-18 clang-17 clang-16 \
        clang-15 clang-14 clang-13 clang-12 clang-11 clang; do
        if command -v "$name" >/dev/null 2>&1; then
            command -v "$name"
            return 0
        fi
    done
    return 1
}

# One assignment from .cargo/config.toml. Cargo injects [env] into the
# build script, not into this shell, so the preview reads the file.
config_toml_value() {
    local section=$1
    local key=$2
    awk -v section="$section" -v key="$key" '
        /^\[/ {
            ins = ($0 == "[" section "]")
            next
        }
        ins && $1 == key && $2 == "=" {
            val = $3
            gsub(/^"/, "", val)
            gsub(/"$/, "", val)
            print val
            exit
        }
    ' .cargo/config.toml
}

# First CC or CXX name the cc crate would read for this target.
# A hyphenated name is a real environment variable, so printenv is used.
# A blank value is not a compiler, and the cc crate does not look further.
shell_tool() {
    local prefix=$1
    local target=$2
    local host=$3
    local target_u kind name value
    target_u=${target//[-.]/_}
    kind=HOST
    if [[ -n $host && $host != "$target" ]]; then
        kind=TARGET
    fi
    local names=(
        "${prefix}_${target}"
        "${prefix}_${target_u}"
        "${kind}_${prefix}"
        "$prefix"
    )
    for name in "${names[@]}"; do
        if value=$(printenv "$name"); then
            value=${value#"${value%%[![:space:]]*}"}
            value=${value%"${value##*[![:space:]]}"}
            if [[ -z $value ]]; then
                return 1
            fi
            printf '%s\n' "$value"
            return 0
        fi
    done
    return 1
}

tool_version() {
    local bin=$1
    local line=""
    if [[ $bin == zig ]]; then
        line=$(zig version 2>/dev/null) || line=""
    else
        line=$("$bin" --version 2>/dev/null) || line=""
    fi
    printf '%s' "${line%%$'\n'*}"
}

describe_tool() {
    local bin=$1
    local ver
    if [[ -z $bin ]]; then
        printf 'missing'
        return 0
    fi
    if [[ $bin != zig ]] && ! command -v "$bin" >/dev/null 2>&1 && [[ ! -x $bin ]]; then
        printf '%s (missing)' "$bin"
        return 0
    fi
    ver=$(tool_version "$bin")
    if [[ -n $ver ]]; then
        printf '%s (%s)' "$bin" "$ver"
    else
        printf '%s' "$bin"
    fi
}

# Linux hash objects. zig (--glibc) stays on zig. A shell CC or CXX wins
# for that language. AArch64 may name the compiler with VAIM_AARCH64_CLANG.
resolve_linux_compilers() {
    local target=$1
    local host=$2
    linux_cc=""
    linux_cxx=""
    if [[ -n ${glibc_version:-} ]]; then
        linux_cc=zig
        linux_cxx=zig
        return 0
    fi
    local cc_shell="" cxx_shell="" fallback=""
    cc_shell=$(shell_tool CC "$target" "$host" || true)
    cxx_shell=$(shell_tool CXX "$target" "$host" || true)
    if [[ -z $cc_shell || -z $cxx_shell ]]; then
        if [[ $target == aarch64-* && -n ${VAIM_AARCH64_CLANG:-} ]]; then
            if [[ ! -f $VAIM_AARCH64_CLANG ]]; then
                echo "VAIM_AARCH64_CLANG=${VAIM_AARCH64_CLANG} is not a file" >&2
                return 1
            fi
            fallback=$VAIM_AARCH64_CLANG
        else
            fallback=$(find_clang || true)
        fi
    fi
    linux_cc=${cc_shell:-$fallback}
    linux_cxx=${cxx_shell:-$fallback}
    if [[ -z $linux_cc || -z $linux_cxx ]]; then
        echo "Linux hash objects need clang 11 or newer on PATH (clang-21 down to clang-11, or clang). Install clang (sudo apt install clang)." >&2
        return 1
    fi
}

resolve_windows_compilers() {
    local host=$1
    local target=x86_64-pc-windows-gnu
    win_cc=$(shell_tool CC "$target" "$host" || true)
    win_cxx=$(shell_tool CXX "$target" "$host" || true)
    if [[ -z $win_cc ]]; then
        win_cc=$(config_toml_value env CC_x86_64_pc_windows_gnu)
    fi
    if [[ -z $win_cxx ]]; then
        win_cxx=$(config_toml_value env CXX_x86_64_pc_windows_gnu)
    fi
}

target_linker() {
    local target=$1
    local key value from_file
    key=CARGO_TARGET_${target//[-.]/_}
    key=${key^^}_LINKER
    value=$(printenv "$key" || true)
    value=${value#"${value%%[![:space:]]*}"}
    value=${value%"${value##*[![:space:]]}"}
    if [[ -n $value ]]; then
        printf '%s\n' "$value"
        return 0
    fi
    if [[ -n ${RUSTC_LINKER:-} ]]; then
        printf '%s\n' "$RUSTC_LINKER"
        return 0
    fi
    from_file=$(config_toml_value "target.${target}" linker)
    if [[ -n $from_file ]]; then
        printf '%s\n' "$from_file"
        return 0
    fi
    printf 'cc\n'
}

format_compile() {
    local cc=$1
    local cxx=$2
    local left right
    left=$(describe_tool "$cc")
    right=$(describe_tool "$cxx")
    if [[ $cc == "$cxx" ]]; then
        printf '%s' "$left"
    else
        printf 'c %s, c++ %s' "$left" "$right"
    fi
}

# One line per target this run will build. The cargo warning printed
# while compiling is the check that the same compiler was used.
print_toolchain_line() {
    local label=$1
    local target=$2
    local host=$3
    local kind=native
    local compile link
    if [[ -n $host && $host != "$target" ]]; then
        kind=cross
    fi
    if [[ $target == x86_64-pc-windows-gnu ]]; then
        resolve_windows_compilers "$host" || return 1
        compile=$(format_compile "$win_cc" "$win_cxx")
    else
        resolve_linux_compilers "$target" "$host" || return 1
        compile=$(format_compile "$linux_cc" "$linux_cxx")
    fi
    link=$(describe_tool "$(target_linker "$target")")
    printf 'Toolchain %s: %s %s, compile %s, link %s\n' \
        "$label" "$kind" "$target" "$compile" "$link"
    if [[ $compile == *"(missing)"* || $compile == missing || $link == *"(missing)"* ]]; then
        if [[ $target == x86_64-pc-windows-gnu ]]; then
            echo "MinGW C++ compiler is missing: ${win_cxx:-${win_cc:-x86_64-w64-mingw32-g++-posix}}" >&2
            echo "Install the POSIX thread build of the x86_64 MinGW cross compiler." >&2
        fi
        return 1
    fi
}

print_build_toolchains() {
    local host=$1
    print_toolchain_line host "$host" "$host" || return 1
    if [[ $build_windows -eq 1 ]]; then
        print_toolchain_line windows x86_64-pc-windows-gnu "$host" || return 1
    fi
    if [[ $build_aarch64 -eq 1 ]]; then
        print_toolchain_line aarch64 aarch64-unknown-linux-gnu "$host" || return 1
    fi
}

clear_stale_release_archives() {
    local dist_dir=$1
    local stale
    if [[ ! -d "$dist_dir" ]]; then
        echo "No directory: $dist_dir" >&2
        return 1
    fi
    for stale in "$dist_dir"/vaim-*.tar.gz "$dist_dir"/vaim-*.zip; do
        [[ -f "$stale" ]] || continue
        rm -f -- "$stale"
    done
}

set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: ./build.sh [--opencl] [--avx | --no-avx] [--bmi2 | --no-bmi2] [--avx512 | --no-avx512] [--lanes | --no-lanes] [--aarch64] [--windows] [--glibc [VERSION]]" >&2
    echo "--glibc needs zig 0.14.1 or newer and cargo-zigbuild." >&2
}

build_aarch64=0
build_windows=0
force_avx=0
force_no_avx=0
force_bmi2=0
force_no_bmi2=0
force_avx512=0
force_no_avx512=0
force_lanes=0
force_no_lanes=0
glibc_seen=0
cargo_features=()
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
    arg=${args[$i]}
    i=$((i + 1))
    case $arg in
        --glibc)
            if [[ $glibc_seen -eq 1 ]]; then
                echo "--glibc was given twice." >&2
                usage
                exit 1
            fi
            glibc_seen=1
            if [[ $i -lt ${#args[@]} && ${args[$i]} != --* ]]; then
                glibc_version=$(glibc_normalize "${args[$i]}")
                i=$((i + 1))
            else
                glibc_version=2.23
            fi
            ;;
        --opencl)
            cargo_features=(--features opencl)
            ;;
        --avx)
            force_avx=1
            ;;
        --no-avx)
            force_no_avx=1
            ;;
        --bmi2)
            force_bmi2=1
            ;;
        --no-bmi2)
            force_no_bmi2=1
            ;;
        --avx512)
            force_avx512=1
            ;;
        --no-avx512)
            force_no_avx512=1
            ;;
        --lanes)
            force_lanes=1
            ;;
        --no-lanes)
            force_no_lanes=1
            ;;
        --aarch64)
            build_aarch64=1
            ;;
        --windows)
            build_windows=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            usage
            exit 1
            ;;
    esac
done

reject_flags() {
    echo "$1" >&2
    usage
    exit 1
}

if [[ $force_avx -eq 1 && $force_no_avx -eq 1 ]]; then
    reject_flags "--avx and --no-avx cannot be used together."
fi
if [[ $force_bmi2 -eq 1 && $force_no_bmi2 -eq 1 ]]; then
    reject_flags "--bmi2 and --no-bmi2 cannot be used together."
fi
if [[ $force_avx512 -eq 1 && $force_no_avx512 -eq 1 ]]; then
    reject_flags "--avx512 and --no-avx512 cannot be used together."
fi
if [[ $force_lanes -eq 1 && $force_no_lanes -eq 1 ]]; then
    reject_flags "--lanes and --no-lanes cannot be used together."
fi
if [[ $force_no_avx -eq 1 && $force_avx512 -eq 1 ]]; then
    reject_flags "--no-avx and --avx512 cannot be used together."
fi
if [[ $force_no_avx -eq 1 && $force_lanes -eq 1 ]]; then
    reject_flags "--no-avx and --lanes cannot be used together."
fi

# Read the whole rustc report. An early awk exit SIGPIPEs rustc, and pipefail
# would then abort the script.
read_host_triple() {
    local triple
    triple=$(rustc -vV | awk '/^host: / { print $2 }')
    if [[ -z ${triple:-} ]]; then
        echo "Could not read the rustc host triple." >&2
        return 1
    fi
    printf '%s\n' "$triple"
}

# A -v3 archive is always x86-64-v3. Windows is a release archive even
# without --glibc. A local x86_64 build without --glibc and without
# --windows still accepts these overrides. --glibc on aarch64 does not
# build an x86_64 binary, so those flags stay as they are there.
if [[ $force_no_avx -eq 1 || $force_no_bmi2 -eq 1 || $force_avx512 -eq 1 ]]; then
    v3_release=0
    if [[ $build_windows -eq 1 ]]; then
        v3_release=1
    elif [[ -n ${glibc_version:-} ]]; then
        case $(uname -m) in
            x86_64|amd64) v3_release=1 ;;
        esac
    fi
    if [[ $v3_release -eq 1 ]]; then
        reject_flags "A -v3 release archive is x86-64-v3, so --no-avx, --no-bmi2, and --avx512 are not allowed."
    fi
fi

if [[ -n ${glibc_version:-} ]]; then
    require_zig_tools
fi

if [[ ${#cargo_features[@]} -eq 0 ]]; then
    echo "Build: CPU ONLY"
else
    echo "Build: CPU + GPU (OpenCL)"
fi
targets="host"
if [[ $build_aarch64 -eq 1 ]]; then
    targets="$targets, aarch64"
fi
if [[ $build_windows -eq 1 ]]; then
    targets="$targets, windows"
fi
echo "Targets: $targets"
if [[ -n ${glibc_version:-} ]]; then
    echo "glibc: $glibc_version"
fi

# Flags that appear on every core. A mixed machine stays off a feature when
# any core lacks it, so the host binary can run on each core.
read_cpu_flags() {
    awk '
        $1 == "flags" || $1 == "Features" {
            n++
            for (i = 3; i <= NF; i++) count[$i]++
        }
        END {
            if (n == 0) exit 2
            for (k in count) if (count[k] == n) print k
        }
    ' "$1"
}

load_cpuinfo() {
    local file=/proc/cpuinfo
    cpuinfo_state=missing
    flag_words=""
    if [[ ! -r $file ]]; then
        return 0
    fi
    local text status=0
    text=$(read_cpu_flags "$file") || status=$?
    if [[ $status -eq 2 ]]; then
        cpuinfo_state=empty
        return 0
    fi
    if [[ $status -ne 0 ]]; then
        echo "Could not read CPU flags from $file" >&2
        exit 1
    fi
    cpuinfo_state=ok
    flag_words=$(printf '%s ' $text)
}

has_flag() {
    [[ $cpuinfo_state == ok && " $flag_words" == *" $1 "* ]]
}

present_flags() {
    local name out=""
    for name in "$@"; do
        if has_flag "$name"; then
            out+="$name "
        fi
    done
    printf '%s\n' "${out% }"
}

# Turn a feature on only when it was off, and record which flag did it.
enable_for() {
    local why=$1
    local -n bit=$2
    local -n reason=$3
    if [[ $bit -eq 0 ]]; then
        bit=1
        reason=$why
    fi
}

# x86_64 compile choice. detect reads the loaded CPU flags. full starts with
# every feature on. An x86-64-v3 release uses full and does not follow the
# build machine. full is also a host with no flags.
resolve_x86() {
    local base=$1
    local full_why=${2:-default}
    aes_on=1
    avx_on=1
    bmi2_on=1
    # AVX-512 stays off unless --avx512 is passed. An x86-64-v3 release, a
    # host with no flags, and a host that lists the AVX-512 flags all follow
    # that. --avx512 is rejected on a v3 release before this function runs.
    avx512_on=0
    lanes_on=1
    aes_why=$full_why
    avx_why=$full_why
    bmi2_why=$full_why
    avx512_why=$full_why
    lanes_why=$full_why
    if [[ $base == detect ]]; then
        aes_on=0
        avx_on=0
        bmi2_on=0
        avx512_on=0
        lanes_on=0
        aes_why=detected
        avx_why=detected
        bmi2_why=detected
        avx512_why=default
        lanes_why=detected
        if has_flag aes && has_flag pclmulqdq && has_flag ssse3; then
            aes_on=1
        fi
        if has_flag avx && has_flag avx2; then
            avx_on=1
        fi
        if has_flag bmi2; then
            bmi2_on=1
        fi
        if [[ $aes_on -eq 1 && $avx_on -eq 1 ]]; then
            lanes_on=1
        fi
    fi

    if [[ $force_avx -eq 1 ]]; then
        avx_on=1
        avx_why="--avx"
        enable_for "--avx" aes_on aes_why
    fi
    if [[ $force_no_avx -eq 1 ]]; then
        avx_on=0
        avx_why="--no-avx"
    fi
    if [[ $force_bmi2 -eq 1 ]]; then
        bmi2_on=1
        bmi2_why="--bmi2"
    fi
    if [[ $force_no_bmi2 -eq 1 ]]; then
        bmi2_on=0
        bmi2_why="--no-bmi2"
    fi
    if [[ $force_avx512 -eq 1 ]]; then
        avx512_on=1
        avx512_why="--avx512"
        enable_for "--avx512" avx_on avx_why
        enable_for "--avx512" aes_on aes_why
    fi
    if [[ $force_no_avx512 -eq 1 ]]; then
        avx512_on=0
        avx512_why="--no-avx512"
    fi
    if [[ $force_lanes -eq 1 ]]; then
        lanes_on=1
        lanes_why="--lanes"
        enable_for "--lanes" avx_on avx_why
        enable_for "--lanes" aes_on aes_why
    fi
    if [[ $force_no_lanes -eq 1 ]]; then
        lanes_on=0
        lanes_why="--no-lanes"
    fi

    # AVX asked for by itself brings lanes back.
    if [[ $force_avx -eq 1 && $force_no_lanes -eq 0 && $force_lanes -eq 0 ]]; then
        if [[ $aes_on -eq 1 && $avx_on -eq 1 && $lanes_on -eq 0 ]]; then
            lanes_on=1
            lanes_why="--avx"
        fi
    fi

    if [[ $avx_on -eq 0 && $force_lanes -eq 0 ]]; then
        lanes_on=0
        lanes_why=$avx_why
    fi
    if [[ $aes_on -eq 0 ]]; then
        avx_on=0
        avx_why=$aes_why
        lanes_on=0
        lanes_why=$aes_why
    fi
    if [[ $avx_on -eq 0 && $force_avx512 -eq 0 ]]; then
        avx512_on=0
        if [[ $force_no_avx512 -eq 1 ]]; then
            avx512_why="--no-avx512"
        else
            avx512_why=$avx_why
        fi
    fi
}

state_word() {
    if [[ $1 -eq 1 ]]; then
        printf on
    else
        printf off
    fi
}

print_x86() {
    local title=$1
    if [[ $aes_on -eq 0 ]]; then
        local why=portable
        if [[ $cpuinfo_state == ok ]]; then
            local missing="" name
            for name in aes pclmulqdq ssse3; do
                if ! has_flag "$name"; then
                    missing+="$name "
                fi
            done
            if [[ -n $missing ]]; then
                why="portable (missing ${missing% })"
            fi
        fi
        echo "$title: $why"
        return
    fi
    echo "$title: AES-NI on ($aes_why), AVX2 $(state_word "$avx_on") ($avx_why), BMI2 $(state_word "$bmi2_on") ($bmi2_why), AVX-512 $(state_word "$avx512_on") ($avx512_why), lanes $(state_word "$lanes_on") ($lanes_why)"
}

resolve_aarch64_host() {
    aes_on=1
    avx_on=1
    lanes_on=1
    aes_why=detected
    lanes_why=detected
    if [[ $cpuinfo_state == ok ]]; then
        if ! has_flag aes || ! has_flag pmull; then
            aes_on=0
            lanes_on=0
        fi
    elif [[ $cpuinfo_state == empty ]]; then
        aes_why="no CPU flags"
        lanes_why="no CPU flags"
    else
        aes_why="cpuinfo unavailable"
        lanes_why="cpuinfo unavailable"
    fi
    if [[ $force_lanes -eq 1 ]]; then
        enable_for "--lanes" aes_on aes_why
        lanes_on=1
        lanes_why="--lanes"
    fi
    if [[ $force_no_lanes -eq 1 ]]; then
        lanes_on=0
        lanes_why="--no-lanes"
    fi
    if [[ $aes_on -eq 0 ]]; then
        lanes_on=0
        lanes_why=$aes_why
    fi
}

print_aarch64() {
    if [[ $aes_on -eq 0 ]]; then
        local why=portable
        if [[ $cpuinfo_state == ok ]]; then
            local missing="" name
            for name in aes pmull; do
                if ! has_flag "$name"; then
                    missing+="$name "
                fi
            done
            if [[ -n $missing ]]; then
                why="portable (missing ${missing% })"
            fi
        fi
        echo "Host aarch64: $why"
    else
        echo "Host aarch64: AES on ($aes_why), lanes $(state_word "$lanes_on") ($lanes_why)"
    fi
    if [[ $force_avx -eq 1 ]]; then
        echo "--avx applies to x86_64 binaries."
    elif [[ $force_no_avx -eq 1 ]]; then
        echo "--no-avx applies to x86_64 binaries."
    fi
    if [[ $force_bmi2 -eq 1 ]]; then
        echo "--bmi2 applies to x86_64 binaries."
    elif [[ $force_no_bmi2 -eq 1 ]]; then
        echo "--no-bmi2 applies to x86_64 binaries."
    fi
    if [[ $force_avx512 -eq 1 ]]; then
        echo "--avx512 applies to x86_64 binaries."
    elif [[ $force_no_avx512 -eq 1 ]]; then
        echo "--no-avx512 applies to x86_64 binaries."
    fi
}

load_cpuinfo
host_kind=$(uname -m)
host_clear=0
host_aes=1
host_avx=1
host_bmi2=1
host_avx512=0
host_lanes=1
case $host_kind in
    x86_64|amd64)
        if [[ -n ${glibc_version:-} ]]; then
            resolve_x86 full "x86-64-v3"
        elif [[ $cpuinfo_state == ok ]]; then
            echo "Host CPU: $(present_flags sse2 ssse3 sse4_1 sse4_2 pclmulqdq aes avx avx2 bmi2 fma avx512f avx512dq avx512cd avx512bw avx512vl)"
            resolve_x86 detect
        elif [[ $cpuinfo_state == empty ]]; then
            resolve_x86 full "no CPU flags"
        else
            resolve_x86 full "cpuinfo unavailable"
        fi
        print_x86 "Host x86_64"
        host_aes=$aes_on
        host_avx=$avx_on
        host_bmi2=$bmi2_on
        host_avx512=$avx512_on
        host_lanes=$lanes_on
        ;;
    aarch64|arm64)
        if [[ $cpuinfo_state == ok ]]; then
            echo "Host CPU: $(present_flags fp asimd aes pmull sha1 sha2 crc32 sve sve2)"
        fi
        resolve_aarch64_host
        print_aarch64
        host_aes=$aes_on
        host_avx=1
        host_bmi2=0
        host_avx512=0
        host_lanes=$lanes_on
        ;;
    *)
        echo "Host $host_kind: ISA flags unchanged"
        host_clear=1
        ;;
esac

if [[ $build_windows -eq 1 ]]; then
    resolve_x86 full "x86-64-v3"
    print_x86 "Windows x86_64"
    win_aes=$aes_on
    win_avx=$avx_on
    win_bmi2=$bmi2_on
    win_avx512=$avx512_on
    win_lanes=$lanes_on
fi

# Cross aarch64 stays fully featured unless a lanes flag says otherwise.
# --no-avx is an x86_64 switch and does not drop the crypto march.
aa_aes=1
aa_avx=1
aa_bmi2=0
aa_avx512=0
aa_lanes=1
if [[ $force_no_lanes -eq 1 ]]; then
    aa_lanes=0
fi
if [[ $force_lanes -eq 1 ]]; then
    aa_aes=1
    aa_lanes=1
fi

# Absolute prefixes only. A space or '=' would split a compiler flag.
release_prefix_ok() {
    local path=$1
    if [[ -z $path || $path != /* || $path == *" "* || $path == *$'\t'* \
        || $path == *$'\n'* || $path == *"="* ]]; then
        echo "Release path remap needs an absolute path without spaces or '='." >&2
        return 1
    fi
}

# Rust matches the first prefix. GCC -ffile-prefix-map matches the last.
# Longer prefixes are listed first for rustc and last for the C compilers.
# An inherited CARGO_ENCODED_RUSTFLAGS wins over RUSTFLAGS, so the remap is
# appended to that encoded list and RUSTFLAGS is cleared for the child.
prepare_release_remap() {
    local root cargo_home
    root=$(pwd -P)
    cargo_home=$(readlink -f "${CARGO_HOME:-$HOME/.cargo}") || {
        echo "Release path remap could not resolve the cargo home." >&2
        return 1
    }
    release_prefix_ok "$root" || return 1
    release_prefix_ok "$cargo_home" || return 1
    local -a rust_args=()
    if [[ -n ${CARGO_ENCODED_RUSTFLAGS:-} ]]; then
        local saved_ifs=$IFS
        IFS=$'\037'
        read -r -a rust_args <<< "$CARGO_ENCODED_RUSTFLAGS"
        IFS=$saved_ifs
    elif [[ -n ${RUSTFLAGS:-} ]]; then
        read -r -a rust_args <<< "$RUSTFLAGS"
    fi
    local -a file_maps=()
    if [[ ${#root} -ge ${#cargo_home} ]]; then
        rust_args+=(
            "--remap-path-prefix=${root}=/src"
            "--remap-path-prefix=${cargo_home}=/cargo"
        )
        file_maps+=(
            "-ffile-prefix-map=${cargo_home}=/cargo"
            "-ffile-prefix-map=${root}=/src"
        )
    else
        rust_args+=(
            "--remap-path-prefix=${cargo_home}=/cargo"
            "--remap-path-prefix=${root}=/src"
        )
        file_maps+=(
            "-ffile-prefix-map=${root}=/src"
            "-ffile-prefix-map=${cargo_home}=/cargo"
        )
    fi
    local encoded=""
    local arg
    if [[ ${#rust_args[@]} -gt 0 ]]; then
        for arg in "${rust_args[@]}"; do
            [[ -z $arg ]] && continue
            if [[ -n $encoded ]]; then
                encoded+=$'\037'
            fi
            encoded+=$arg
        done
    fi
    local cflags=${CFLAGS:-}
    local cxxflags=${CXXFLAGS:-}
    local flag
    for flag in "${file_maps[@]}"; do
        if [[ -n $cflags ]]; then
            cflags+=" "
        fi
        cflags+=$flag
        if [[ -n $cxxflags ]]; then
            cxxflags+=" "
        fi
        cxxflags+=$flag
    done
    release_rustflags_encoded=$encoded
    release_cflags=$cflags
    release_cxxflags=$cxxflags
}

# The name and triple are printed once, then the five ISA values are prefixed
# on that cargo command, so a variable inherited from the shell cannot change
# the next target. clear drops all five.
# With --glibc, a Linux target is cargo zigbuild --target <triple>.<version>.
# Windows stays on cargo build.
cargo_release() {
    local name=$1
    local build_triple=$2
    local aes=$3
    local avx=$4
    local bmi2=$5
    local avx512=$6
    local lanes=$7
    shift 7
    announce_build "$name" "$build_triple"
    local -a cargo=(cargo build --release)
    local -a args=()
    local triple=""
    if [[ -n ${glibc_version:-} ]]; then
        while [[ $# -gt 0 ]]; do
            if [[ $1 == --target ]]; then
                triple=$2
                shift 2
            else
                args+=("$1")
                shift
            fi
        done
        if [[ -z $triple ]]; then
            triple=$host
        fi
        case $triple in
            *-linux-gnu)
                zig_release_env "$triple"
                cargo=(cargo zigbuild --release --target "${triple}.${glibc_version}")
                ;;
            *)
                if [[ -n $triple ]]; then
                    args=(--target "$triple" "${args[@]}")
                fi
                ;;
        esac
    else
        args=("$@")
    fi
    # VAIM_GLIBC is not exported. The Linux zigbuild gets it on this command.
    # Windows and every other cargo command clear it, so a value inherited
    # from the parent shell cannot select zig's -mcpu spellings.
    # VAIM_CPU_LEVEL=v3 is the same: only the x86_64 release command sets it.
    # A local build and a plain cargo build leave it unset.
    # GNU env stops reading options at the first name=value, so every -u
    # comes before the assignments. An aarch64 --glibc command sets
    # VAIM_GLIBC and clears VAIM_CPU_LEVEL; the other way around makes env
    # try to run a program named -u.
    local vaim_glibc
    vaim_glibc=$(vaim_glibc_for_target "$triple")
    local -a env_opts=()
    local -a env_sets=()
    if [[ -n $vaim_glibc ]]; then
        env_sets+=(VAIM_GLIBC="$vaim_glibc")
    else
        env_opts+=(-u VAIM_GLIBC)
    fi
    case $build_triple in
        x86_64-unknown-linux-gnu)
            if [[ -n ${glibc_version:-} ]]; then
                env_sets+=(VAIM_CPU_LEVEL=v3)
            else
                env_opts+=(-u VAIM_CPU_LEVEL)
            fi
            ;;
        x86_64-pc-windows-gnu)
            env_sets+=(VAIM_CPU_LEVEL=v3)
            ;;
        *)
            env_opts+=(-u VAIM_CPU_LEVEL)
            ;;
    esac
    prepare_release_remap
    env_opts+=(-u RUSTFLAGS)
    env_sets+=(
        CARGO_ENCODED_RUSTFLAGS="$release_rustflags_encoded"
        CFLAGS="$release_cflags"
        CXXFLAGS="$release_cxxflags"
    )
    # bash before 4.4 treats an empty "${array[@]}" as unbound when set -u.
    local -a launch=(env)
    if [[ ${#env_opts[@]} -gt 0 ]]; then
        launch+=("${env_opts[@]}")
    fi
    if [[ $aes == clear ]]; then
        launch+=(-u VAIM_AES -u VAIM_AVX -u VAIM_BMI2 -u VAIM_AVX512 -u VAIM_LANES)
    fi
    if [[ ${#env_sets[@]} -gt 0 ]]; then
        launch+=("${env_sets[@]}")
    fi
    if [[ $aes != clear ]]; then
        launch+=(VAIM_AES=$aes VAIM_AVX=$avx VAIM_BMI2=$bmi2 VAIM_AVX512=$avx512 VAIM_LANES=$lanes)
    fi
    launch+=("${cargo[@]}")
    if [[ ${#args[@]} -gt 0 ]]; then
        launch+=("${args[@]}")
    fi
    "${launch[@]}"
}

# Default strip (not --strip-unneeded). Dynamic symbols stay, so the glibc
# check can still read them. -R drops .comment and .note.gnu.build-id, which
# the default strip keeps. A named section that is already absent is not an
# error. Missing tool or binary fails the build.
strip_release_binary() {
    local bin=$1
    local tool=$2
    if [[ ! -f $bin ]]; then
        echo "Release binary is missing: $bin" >&2
        return 1
    fi
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "strip tool is missing: $tool" >&2
        return 1
    fi
    "$tool" -R .comment -R .note.gnu.build-id -- "$bin"
}

# zig cc/c++ for this Linux triple. libc++ stays static, so the link does
# not record GLIBCXX.
zig_release_env() {
    local triple=$1
    local zig_target cc_var cxx_var wrapper_dir
    zig_target=$(zig_cpu_target "$triple")
    wrapper_dir="$(pwd)/target/zig-wrappers"
    write_zig_cc_wrapper "$wrapper_dir/zig-cc-${triple}" cc "$zig_target"
    write_zig_cc_wrapper "$wrapper_dir/zig-cxx-${triple}" c++ "$zig_target"
    cc_var=CC_${triple//-/_}
    cxx_var=CXX_${triple//-/_}
    export "${cc_var}=${wrapper_dir}/zig-cc-${triple}"
    export "${cxx_var}=${wrapper_dir}/zig-cxx-${triple}"
}

zig_cpu_target() {
    local triple=$1
    case $triple in
        x86_64-unknown-linux-gnu)
            printf 'x86_64-linux-gnu.%s\n' "$glibc_version"
            ;;
        aarch64-unknown-linux-gnu)
            printf 'aarch64-linux-gnu.%s\n' "$glibc_version"
            ;;
        *)
            echo "No zig glibc target for ${triple}." >&2
            return 1
            ;;
    esac
}

# Windows ships the MinGW runtime beside vaim.exe. Pin the packages that
# provide the three DLLs. The two GCC runtime DLLs must match each other,
# and that binary package version must match THIRD_PARTY_NOTICES.
# libwinpthread is recorded and is not part of that pin.
stage=
mingw_pin_note=
cleanup_build() {
    if [[ -n ${stage:-} ]]; then
        rm -rf "$stage"
    fi
}
trap cleanup_build EXIT

pin_mingw_one() {
    local pkg=$1
    local ver src name sver
    if ! ver=$(dpkg-query -W -f '${Version}' "$pkg" 2>/dev/null); then
        echo "Could not pin the MinGW toolchain version: $pkg" >&2
        return 1
    fi
    if [[ -z $ver || $ver == *" "* || $ver == *$'\t'* ]]; then
        echo "Could not pin the MinGW toolchain version: $pkg" >&2
        return 1
    fi
    src=$(dpkg-query -W -f '${Source}' "$pkg" 2>/dev/null || true)
    if [[ $src =~ ^([^[:space:]]+)[[:space:]]+\((.+)\)$ ]]; then
        name=${BASH_REMATCH[1]}
        sver=${BASH_REMATCH[2]}
    elif [[ -n $src && $src != *" "* ]]; then
        name=$src
        sver=$ver
    elif [[ -z $src ]]; then
        name=$pkg
        sver=$ver
    else
        echo "Could not pin the MinGW toolchain version: $pkg" >&2
        return 1
    fi
    printf '%s\n' "$pkg $ver $name $sver"
}

dll_package() {
    local path=$1
    local base=$2
    local line pkg count
    if [[ ! -f $path ]]; then
        echo "Could not pin the MinGW toolchain version: $base" >&2
        return 1
    fi
    if ! line=$(dpkg -S -- "$path" 2>/dev/null); then
        echo "Could not pin the MinGW toolchain version: $base" >&2
        return 1
    fi
    count=$(printf '%s\n' "$line" | grep -c . || true)
    if [[ $count -ne 1 ]]; then
        echo "Could not pin the MinGW toolchain version: $base" >&2
        return 1
    fi
    pkg=${line%%:*}
    if [[ -z $pkg || $pkg == *" "* || $pkg == *"/"* ]]; then
        echo "Could not pin the MinGW toolchain version: $base" >&2
        return 1
    fi
    printf '%s\n' "$pkg"
}

pin_mingw_runtime() {
    local stdcpp=$1
    local libgcc=$2
    local pthread=$3
    local cmd std_pkg gcc_pkg pthread_pkg
    local std_line gcc_line pthread_line
    local std_name std_ver std_src std_sver
    local gcc_name gcc_ver gcc_src gcc_sver
    local pt_name pt_ver pt_src pt_sver
    for cmd in dpkg dpkg-query; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            echo "Could not pin the MinGW toolchain version: $cmd is missing." >&2
            return 1
        fi
    done
    std_pkg=$(dll_package "$stdcpp" libstdc++-6.dll) || return 1
    gcc_pkg=$(dll_package "$libgcc" libgcc_s_seh-1.dll) || return 1
    pthread_pkg=$(dll_package "$pthread" libwinpthread-1.dll) || return 1
    std_line=$(pin_mingw_one "$std_pkg") || return 1
    gcc_line=$(pin_mingw_one "$gcc_pkg") || return 1
    pthread_line=$(pin_mingw_one "$pthread_pkg") || return 1
    read -r std_name std_ver std_src std_sver <<<"$std_line"
    read -r gcc_name gcc_ver gcc_src gcc_sver <<<"$gcc_line"
    read -r pt_name pt_ver pt_src pt_sver <<<"$pthread_line"
    if [[ $std_name != "$std_pkg" || -z $std_ver || -z $std_src || -z $std_sver \
        || $gcc_name != "$gcc_pkg" || -z $gcc_ver || -z $gcc_src || -z $gcc_sver \
        || $pt_name != "$pthread_pkg" || -z $pt_ver || -z $pt_src || -z $pt_sver ]]; then
        echo "Could not pin the MinGW toolchain version: libstdc++-6.dll, libgcc_s_seh-1.dll, or libwinpthread-1.dll" >&2
        return 1
    fi
    if ! mingw_gcc_pins_match "$std_pkg" "$std_ver" "$std_src" "$std_sver" "$gcc_pkg" "$gcc_ver" "$gcc_src" "$gcc_sver"; then
        return 1
    fi
    mingw_notice_matches "$(pwd)/THIRD_PARTY_NOTICES" "$std_pkg" "$std_ver" || return 1
    mingw_notice_matches "$(pwd)/THIRD_PARTY_NOTICES" "$gcc_pkg" "$gcc_ver" || return 1
    mingw_pin_note="libstdc++-6.dll ${std_pkg}=${std_ver}"$'\n'
    mingw_pin_note+="libgcc_s_seh-1.dll ${gcc_pkg}=${gcc_ver}"$'\n'
    mingw_pin_note+="source ${std_src}=${std_sver}"$'\n'
    mingw_pin_note+="libwinpthread-1.dll ${pt_name}=${pt_ver} (${pt_src} ${pt_sver})"$'\n'
}

if [[ $build_windows -eq 1 ]]; then
    if ! command -v zip >/dev/null 2>&1; then
        echo "zip is missing. Install the zip package." >&2
        exit 1
    fi

    # Cargo links the POSIX thread compilers. The win32 DLLs are the wrong runtime.
    # Ask that compiler where its DLLs live, so this does not depend on one distro layout.
    mingw_cxx=x86_64-w64-mingw32-g++-posix
    if ! command -v "$mingw_cxx" >/dev/null 2>&1; then
        echo "MinGW C++ compiler is missing: $mingw_cxx" >&2
        echo "Install the POSIX thread build of the x86_64 MinGW cross compiler." >&2
        exit 1
    fi

    mingw_runtime() {
        local name=$1
        local found
        found=$("$mingw_cxx" -print-file-name="$name")
        if [[ $found == "$name" || ! -f $found ]]; then
            echo "MinGW runtime is missing: $name" >&2
            echo "$mingw_cxx did not locate it." >&2
            return 1
        fi
        readlink -f "$found"
    }

    missing=0
    stdcpp=$(mingw_runtime libstdc++-6.dll) || missing=1
    libgcc=$(mingw_runtime libgcc_s_seh-1.dll) || missing=1
    pthread=$(mingw_runtime libwinpthread-1.dll) || missing=1
    if [[ $missing -ne 0 ]]; then
        exit 1
    fi
    pin_mingw_runtime "$stdcpp" "$libgcc" "$pthread"
fi

# One read, before any compile. An aarch64 host plus --aarch64 would pack
# two archives under the same name.
host=$(read_host_triple) || exit 1
if [[ -n ${glibc_version:-} ]]; then
    case $host in
        *-linux-gnu) ;;
        *)
            echo "--glibc does not apply to host ${host}." >&2
            exit 1
            ;;
    esac
fi
if [[ $build_aarch64 -eq 1 && $host == aarch64-unknown-linux-gnu ]]; then
    echo "The host build and the aarch64 build would write the same archive." >&2
    exit 1
fi

print_build_toolchains "$host" || exit 1

if [[ -n ${glibc_version:-} ]]; then
    host_bin="target/$host/release/vaim"
else
    host_bin=target/release/vaim
fi
if [[ $host_clear -eq 1 ]]; then
    cargo_release host "$host" clear 0 0 0 0 "${cargo_features[@]}" --bin vaim
else
    cargo_release host "$host" "$host_aes" "$host_avx" "$host_bmi2" "$host_avx512" "$host_lanes" "${cargo_features[@]}" --bin vaim
fi
strip_release_binary "$host_bin" strip

if [[ -n ${glibc_version:-} ]]; then
    check_glibc_file "$glibc_version" "$host_bin"
fi

if [[ $build_windows -eq 1 ]]; then
    cargo_release windows x86_64-pc-windows-gnu "$win_aes" "$win_avx" "$win_bmi2" "$win_avx512" "$win_lanes" "${cargo_features[@]}" --target x86_64-pc-windows-gnu --bin vaim
    strip_release_binary target/x86_64-pc-windows-gnu/release/vaim.exe x86_64-w64-mingw32-strip
    windows=target/windows
    mkdir -p "$windows"
    cp -a target/x86_64-pc-windows-gnu/release/vaim.exe "$windows/"
    cp -a "$stdcpp" "$libgcc" "$pthread" "$windows/"
    # build.rs already copied THIRD_PARTY_NOTICES here. The repo file is
    # the same text, with no version placeholder to fill in.
fi

if [[ $build_aarch64 -eq 1 ]]; then
    cargo_release aarch64 aarch64-unknown-linux-gnu "$aa_aes" "$aa_avx" "$aa_bmi2" "$aa_avx512" "$aa_lanes" "${cargo_features[@]}" --target aarch64-unknown-linux-gnu --bin vaim
    aa_strip=aarch64-linux-gnu-strip
    case $(uname -m) in
        aarch64|arm64) aa_strip=strip ;;
    esac
    strip_release_binary target/aarch64-unknown-linux-gnu/release/vaim "$aa_strip"
    if [[ -n ${glibc_version:-} ]]; then
        check_glibc_file "$glibc_version" "target/aarch64-unknown-linux-gnu/release/vaim"
    fi
fi

version=$(awk -F '"' '/^version = / { print $2; exit }' Cargo.toml)
if [[ -z ${version:-} ]]; then
    echo "Could not read the package version from Cargo.toml." >&2
    exit 1
fi

dist=$(pwd)/target/dist
mkdir -p "$dist"
clear_stale_release_archives "$dist"
stage=$(mktemp -d)

# One directory inside the archive, named like the file, so extract does not
# spill the binary into the current directory.
pack() {
    local name=$1
    local archive=$2
    shift 2
    local folder=$stage/$name
    mkdir -p "$folder"
    cp -a "$@" "$folder/"
    rm -f "$archive"
    case $archive in
        *.tar.gz)
            tar -C "$stage" --owner=0 --group=0 --numeric-owner -czf "$archive" "$name"
            ;;
        *.zip)
            (cd "$stage" && zip -qr "$archive" "$name")
            ;;
        *)
            echo "Unsupported archive name: $archive" >&2
            exit 1
            ;;
    esac
    echo "$archive"
}

# The tag is the glibc the vaim binary needs, not the --glibc argument.
# x86_64 names the CPU level. aarch64 stays unlabeled.
if [[ $host == *-linux-gnu ]]; then
    host_level=$(linux_cpu_level "$host")
    if [[ -n ${glibc_version:-} ]]; then
        host_stem=$(glibc_archive_basename_for_files "$version" "$host" "$host_level" \
            "target/$host/release/vaim")
    else
        host_stem=$(glibc_archive_basename_for_files "$version" "$host" "$host_level" \
            target/release/vaim)
    fi
else
    host_stem="vaim-$version-$host"
fi

if [[ -n ${glibc_version:-} ]]; then
    pack "$host_stem" \
        "$dist/${host_stem}.tar.gz" \
        "target/$host/release/vaim" \
        "target/$host/release/THIRD_PARTY_NOTICES" \
        LICENSE \
        config.json.example
else
    pack "$host_stem" \
        "$dist/${host_stem}.tar.gz" \
        target/release/vaim \
        target/release/THIRD_PARTY_NOTICES \
        LICENSE \
        config.json.example
fi

if [[ $build_aarch64 -eq 1 ]]; then
    aa_stem=$(glibc_archive_basename_for_files "$version" aarch64-unknown-linux-gnu "" \
        target/aarch64-unknown-linux-gnu/release/vaim)
    pack "$aa_stem" \
        "$dist/${aa_stem}.tar.gz" \
        target/aarch64-unknown-linux-gnu/release/vaim \
        target/aarch64-unknown-linux-gnu/release/THIRD_PARTY_NOTICES \
        LICENSE \
        config.json.example
fi

if [[ $build_windows -eq 1 ]]; then
    printf 'Pinned MinGW toolchain:\n%s' "$mingw_pin_note"
    win_stem=$(windows_archive_basename "$version")
    pack "$win_stem" \
        "$dist/${win_stem}.zip" \
        "$windows/vaim.exe" \
        "$windows/libstdc++-6.dll" \
        "$windows/libgcc_s_seh-1.dll" \
        "$windows/libwinpthread-1.dll" \
        "$windows/THIRD_PARTY_NOTICES" \
        LICENSE \
        config.json.example
fi
