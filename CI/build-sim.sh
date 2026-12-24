#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

device_tests=0
test_only=0
case "${1:-}" in
    --device-tests) device_tests=1; shift ;;
    --test) test_only=1; shift ;;
esac
if (( ! device_tests && $# )); then
    echo "Usage: $0 [--test | --device-tests [TEST ...]]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
perf_sim=${PERF_SIM:-0}
case "$perf_sim" in
    0) build_variant=; simulator_kind=functional ;;
    1) build_variant=-perf; simulator_kind=performance ;;
    *) printf 'PERF_SIM must be 0 or 1\n' >&2; exit 2 ;;
esac
if (( ! device_tests )); then
    gdb=${DAYAN_SIM_GDB:-$(command -v gdb-multiarch || command -v riscv64-unknown-elf-gdb || true)}
    if [[ -z "$gdb" ]] || ! command -v "$gdb" > /dev/null; then
        echo "Missing RISC-V GDB: install gdb-multiarch (Ubuntu/Debian: sudo apt-get install gdb-multiarch), or set DAYAN_SIM_GDB to a RISC-V-capable GDB executable." >&2
        exit 1
    fi
    if ! "$gdb" -nx -batch -ex 'set architecture riscv:rv64' > /dev/null 2>&1; then
        echo "GDB '$gdb' cannot select riscv:rv64. Install gdb-multiarch or set DAYAN_SIM_GDB to a RISC-V-capable GDB executable." >&2
        exit 1
    fi
fi
work=${DAYAN_SIM_BUILD_DIR:-"$root/build/release$build_variant"}
# QEMU, the embedded model and firmware all consume the same per-core size.
# Keep each explicit capacity in a separate build tree, even for custom paths.
case "${DAYAN_SIM_URAM_KIB:-}" in
    '') ;;
    768|1536|2048)
        work+="-uram${DAYAN_SIM_URAM_KIB}k"
        build_variant+="-uram${DAYAN_SIM_URAM_KIB}k"
        ;;
    *) echo "DAYAN_SIM_URAM_KIB must be 768, 1536 or 2048" >&2; exit 2 ;;
esac
output=${DAYAN_SIM_OUTPUT_DIR:-"$root/build/dist"}
qemu_source=${QEMU_DIR:-"$root/deps/QEMU"}
dayan_source=${DAYAN_BASE_DIR:-"$root/deps/dayan-base"}
jobs=${JOBS:-16}
mkdir -p -- "$work"
work=$(realpath -- "$work")
if (( ! test_only )); then
    mkdir -p -- "$output"
    output=$(realpath -- "$output")
fi
exec 9>"$work/.build.lock"
flock 9
qemu_source=$(realpath -m -- "$qemu_source")

if [[ ! -f "$qemu_source/configure" && "$qemu_source" == "$root/deps/QEMU" ]]; then
    git -C "$root" submodule update --init deps/QEMU
fi
if [[ ! -f "$qemu_source/configure" ]]; then
    echo "QEMU source not found: $qemu_source" >&2
    exit 1
fi
qemu_ref=$(git -C "$qemu_source" rev-parse HEAD)
qemu_tree="$work/qemu-$qemu_ref"
if [[ ! -f "$qemu_tree/configure" ]]; then
    git -C "$qemu_source" worktree add --force --detach "$qemu_tree" "$qemu_ref"
    if [[ -n ${DAYAN_SIM_URAM_KIB:-} ]]; then
        # Only edit the generated, capacity-specific worktree. The address
        # window stride stays at 2 MiB for every physical capacity.
        sed -i -E "s/^(#define DAYAN_V0_URAM_SIZE +).*/\1$((DAYAN_SIM_URAM_KIB * 1024))/" \
            "$qemu_tree/include/hw/riscv/dayan-memory.h"
    fi
fi
if [[ ! -f "$qemu_tree/system/dayan-embedded/platform.c" ]]; then
    echo "QEMU revision $qemu_ref lacks embedded Dayan support" >&2
    exit 1
fi
if (( perf_sim )) && [[ ! -f "$qemu_tree/include/hw/riscv/dayan-perf.h" ]]; then
    echo "QEMU revision $qemu_ref lacks Dayan performance hooks" >&2
    exit 1
fi

if [[ ! -f "$dayan_source/host/driver/Makefile" && -z ${DAYAN_BASE_DIR:-} ]]; then
    git -C "$root" submodule update --init deps/dayan-base
fi
if [[ ! -f "$dayan_source/host/driver/Makefile" ]]; then
    echo "Dayan-base source not found: $dayan_source" >&2
    exit 1
fi
dayan_ref=$(git -C "$dayan_source" rev-parse HEAD)
dayan_base="$work/dayan-base-$dayan_ref"
if [[ ! -f "$dayan_base/host/driver/Makefile" ]]; then
    git -C "$dayan_source" worktree add --force --detach "$dayan_base" "$dayan_ref"
fi

unexport_build_flags=(env -u CC -u CXX -u AR -u CFLAGS -u CXXFLAGS -u CPPFLAGS -u LDFLAGS \
    -u CROSS_COMPILE -u BUILD_TYPE)
uram_size=$(awk '$2 == "DAYAN_V0_URAM_SIZE" { print $3 }' "$qemu_tree/include/hw/riscv/dayan-memory.h")
if [[ -n ${DAYAN_SIM_URAM_KIB:-} ]] && (( uram_size != DAYAN_SIM_URAM_KIB * 1024 )); then
    echo "Incorrect QEMU URAM capacity in $qemu_tree" >&2
    exit 1
fi
device_config=(HARTS=8 "URAM_SIZE=$uram_size")
base_targets=(host-driver)
emu_targets=(embedded-libs)
cmodel_build="$work/cmodel-objects/$qemu_ref"
cmodel_objects="$cmodel_build"
cmodel_bin="$work/cmodel-bin"
if (( perf_sim )); then
    cmodel_objects+="/perf"
    cmodel_bin+="/perf"
fi
qemu_targets=(dl-riscv64-embedded)
if (( ! device_tests )); then
    base_targets+=(device)
    emu_targets+=(emu-bin)
    qemu_targets+=(dl-riscv64)
fi
"${unexport_build_flags[@]}" make -C "$dayan_base" -j "$jobs" "${base_targets[@]}" "${device_config[@]}"
"${unexport_build_flags[@]}" make -C "$root" -j "$jobs" "${emu_targets[@]}" ARCH_FLAGS= BUILD_TYPE=Release PERF_SIM="$perf_sim" \
    BUILD_DIR="$cmodel_build" OUTPUT_DIR="$work/cmodel-bin" \
    QEMU_DIR="$qemu_tree" QEMU_BIN="$qemu_tree/build/dl-riscv64" DAYAN_BASE_DIR="$dayan_base"
dayan_host_libs="$dayan_base/build/host/driver"
embedded_libs="$cmodel_objects/libDayanEmbedded.a,$dayan_host_libs/libDayanService.a,$dayan_host_libs/libDayanHal.a"
mkdir -p -- "$qemu_tree/build"
(
    cd -- "$qemu_tree/build"
    if [[ ! -f build.ninja || ! -f .dayan-release-config ]]; then
        "${unexport_build_flags[@]}" ../configure --target-list=riscv64-softmmu \
            --without-default-features --enable-tcg --enable-fuse --enable-fdt=system \
            --enable-pixman --disable-werror --disable-rust
        touch .dayan-release-config
    fi
    if [[ ! -f .dayan-embedded-libs || $(cat .dayan-embedded-libs) != "$embedded_libs" ]]; then
        "${unexport_build_flags[@]}" ./pyvenv/bin/meson configure -Ddayan_embedded_libs="$embedded_libs"
        printf '%s\n' "$embedded_libs" > .dayan-embedded-libs
    fi
    "${unexport_build_flags[@]}" ninja "${qemu_targets[@]}"
)
if (( device_tests )); then
    export DAYAN_SIM_PERF_ARGS="$perf_sim"
    exec "${unexport_build_flags[@]}" python3 "$root/CI/run-device-tests.py" \
        --sim "$root/scripts/dayan-sim" --qemu "$qemu_tree/build/dl-riscv64-embedded" \
        --dayan-base "$dayan_base" --output "$work/device-test-runs" \
        --build-jobs "$jobs" --uram-size "$uram_size" "$@"
fi
if (( test_only )) || [[ ${DAYAN_SIM_TEST:-1} == 1 ]]; then
    "${unexport_build_flags[@]}" make -C "$root" -j "$jobs" test ARCH_FLAGS= QEMU_DIR="$qemu_tree" \
        BUILD_DIR="$work/test-objects/$qemu_ref" PERF_SIM="$perf_sim" CFLAGS='-std=c11 -Wall -Wextra -O2' \
        CXXFLAGS='-std=c++20 -Wall -Wextra -O2' LDFLAGS='-lm -lpthread'
fi
if (( perf_sim )) && { (( test_only )) || [[ ${DAYAN_SIM_TEST:-1} == 1 ]]; }; then
    "${unexport_build_flags[@]}" make -C "$root" -j "$jobs" perf-test ARCH_FLAGS= \
        PERF_SIM=1 BUILD_DIR="$cmodel_build" DAYAN_BASE_DIR="$dayan_base" QEMU_DIR="$qemu_tree"
fi

stage=$(mktemp -d "$work/stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
package="$stage/dayan-sim"
install -d "$package"/{firmware,lib,qemu-data,licenses}
install -m 755 "$root/scripts/dayan-sim" "$cmodel_bin/dayan-emu" \
    "$qemu_tree/build/dl-riscv64" "$qemu_tree/build/dl-riscv64-embedded" \
    "$dayan_host_libs/dayan_server" "$package/"
install -m 644 "$root/scripts/dayan_gdb_symbols.py" "$package/"
install -m 644 "$dayan_base/device/bl0/bootrom.elf" "$dayan_base/build/device/npu-os.elf" \
    "$dayan_base/build/device/npu-os-api.elf" "$package/firmware/"
mkdir "$package/firmware/sources"
git -C "$dayan_base" ls-files -z -- device | tar -C "$dayan_base" --null -T - -cf - \
    | tar -C "$package/firmware/sources" -xf -
printf '%s\n' "$dayan_base/device" > "$package/firmware/sources/build-path"
runtime_soname=$(readlink "$dayan_host_libs/libDayanRuntime.so")
install -m 644 "$dayan_host_libs/$runtime_soname" "$package/lib/"
ln -s "$runtime_soname" "$package/lib/libDayanRuntime.so"
install -m 644 "$root/README.md" "$root/README-perf-arch.md" "$package/"
if (( perf_sim )); then
    touch "$package/PERF_SIM"
    install -d "$package/perf-profiles"
    install -m 644 "$root"/perf/profiles/*.json "$package/perf-profiles/"
fi
install -m 644 "$root/LICENSE" "$package/licenses/dayan-emu.txt"
install -m 644 "$qemu_tree/COPYING" "$package/licenses/QEMU.txt"
gdb_data=$(LC_ALL=C "$gdb" -nx -batch -ex 'show data-directory' | sed -n 's/^.*"\(.*\)"\.$/\1/p')
if [[ ! -d "$gdb_data" ]]; then
    echo "GDB data directory not found: $gdb_data" >&2
    exit 1
fi
install -m 755 "$gdb" "$package/gdb-multiarch"
cp -RL "$gdb_data" "$package/gdb-data"
if [[ -f /usr/share/doc/gdb-multiarch/copyright ]]; then
    install -m 644 /usr/share/doc/gdb-multiarch/copyright "$package/licenses/GDB.txt"
fi
gdb_python=$("$gdb" -nx -batch -ex 'python import sysconfig; print(sysconfig.get_path("stdlib"))' 2>/dev/null || true)
gdb_environment=(env "LD_LIBRARY_PATH=$package/lib")
if [[ -d "$gdb_python/encodings" ]]; then
    mkdir -p "$package/gdb-python/lib"
    tar -C "$(dirname -- "$gdb_python")" --exclude=__pycache__ --exclude=site-packages \
        --exclude=dist-packages -cf - "$(basename -- "$gdb_python")" \
        | tar -C "$package/gdb-python/lib" -xf -
    gdb_environment+=("PYTHONHOME=$package/gdb-python")
fi
# Include the firmware and ROMs used by the 64-bit RISC-V system emulator.
install -m 644 "$qemu_tree/pc-bios"/{opensbi-riscv64-generic-fw_dynamic.bin,efi-virtio.rom} \
    "$package/qemu-data/"
cp -R "$qemu_tree/pc-bios/keymaps" "$package/qemu-data/"

# Bundle the QEMU/Dayan native dependencies apart from the system glibc ABI.
for binary in "$package/dayan-emu" "$package/dayan_server" "$package/dl-riscv64" "$package/dl-riscv64-embedded" \
              "$package/lib/libDayanRuntime.so" "$package/gdb-multiarch"; do
    libraries=$(ldd "$binary")
    if [[ "$libraries" == *'not found'* ]]; then
        printf '%s\n' "$libraries" >&2
        exit 1
    fi
    while read -r soname _ library _; do
        case "$soname" in
            libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*|libresolv.so.*) continue ;;
        esac
        if [[ "$library" == /* ]]; then
            install -m 644 "$library" "$package/lib/$soname"
            docs=$(dpkg-query -S "$(realpath "$library")" 2>/dev/null | head -n 1 || true)
            docs=${docs%%: /*}
            if [[ -n "$docs" && -f /usr/share/doc/${docs%:*}/copyright ]]; then
                install -m 644 "/usr/share/doc/${docs%:*}/copyright" "$package/licenses/${docs%:*}.txt"
            fi
        fi
    done <<< "$libraries"
done

version=${CI_COMMIT_TAG:-$(git -C "$root" describe --tags --always --dirty)}
if [[ ! "$version" =~ ^[a-zA-Z0-9._+-]+$ ]]; then
    echo "Invalid archive version: $version" >&2
    exit 1
fi
printf 'Dayan %s simulator %s\nrvtng-cmodel %s\nQEMU %s\ndayan-base %s\n' \
    "$simulator_kind" "$version" "$(git -C "$root" rev-parse HEAD)" "$qemu_ref" \
    "$(git -C "$dayan_base" rev-parse HEAD)" > "$package/VERSION"
printf 'URAM per core %d KiB\n' "$((uram_size / 1024))" >> "$package/VERSION"
"$package/dayan-sim" --help > /dev/null
"$package/dayan-sim" --version
"${gdb_environment[@]}" "$package/gdb-multiarch" --data-directory="$package/gdb-data" \
    -nx -batch -ex 'set architecture riscv:rv64' > /dev/null
if (( test_only )) || [[ ${DAYAN_SIM_SMOKE:-0} == 1 ]]; then
    "${unexport_build_flags[@]}" make -C "$dayan_base/host/driver" -j "$jobs" consecutive-launch-test-bin
    "${unexport_build_flags[@]}" make -C "$dayan_base/device" -j "$jobs" "${device_config[@]}" \
        ../build/device_tests/smoke_test/smoke_test.elf
    fixture=(--client "$dayan_host_libs/tests/consecutive_launches"
             --baremetal "$dayan_base/build/device_tests/smoke_test/smoke_test.elf")
    for index in 0 1; do
        object="$stage/debug-kernel-$index.o"
        clang --target=riscv64-unknown-elf -march=rv64imaf_zicsr_zifencei -mabi=lp64 \
            -mcmodel=medany -mno-relax -msmall-data-limit=0 -ffreestanding -fno-pic \
            -ffunction-sections -fdata-sections -g -gdwarf-$((4 + index)) \
            -I"$dayan_base/device/include/api" -DDEBUG_VALUE="debug_value_$index" \
            -c "$root/CI/kernel-debug-smoke.c" -o "$object"
        fixture+=(--kernel "$object")
    done
    if [[ ${DAYAN_HOST_TESTS:-0} == 1 ]] && (( ! perf_sim )); then
        host_tests_build="$work/host-tests/$dayan_ref"
        "${unexport_build_flags[@]}" cmake -S "$dayan_base/host_tests" -B "$host_tests_build"
        "${unexport_build_flags[@]}" cmake --build "$host_tests_build" --parallel "$jobs"
        fixture+=(--host-tests "$host_tests_build/dayan-host-tests")
    fi
    python3 "$root/CI/smoke-sim.py" "$package/dayan-sim" "${fixture[@]}"
    if (( perf_sim )); then
        clang --target=riscv64-unknown-elf -march=rv64imaf_zicsr -mabi=lp64 \
            -nostdlib -fuse-ld=lld -Wl,-Ttext=0x80000000 \
            "$root/tests/perf_pcu_smoke.S" -o "$stage/perf-pcu.elf"
        printf '%s\n' '{"schema_version":2,"scheduler":{"cpi_x1000":1500}}' > "$stage/perf-pcu.json"
        RVT_PERF_PROFILE="$stage/perf-pcu.json" "$package/dayan-sim" --run --elf "$stage/perf-pcu.elf"
    fi
fi
if (( test_only )); then
    exit 0
fi
archive="dayan-sim-$version$build_variant-linux-$(uname -m).tar.gz"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$stage" -cf - dayan-sim \
    | gzip -n > "$stage/$archive"
(cd -- "$stage" && sha256sum "$archive" > "$archive.sha256")
mv -f -- "$stage/$archive" "$stage/$archive.sha256" "$output/"
if (( perf_sim )); then
    install -d "$output/perf-profiles"
    install -m 644 "$package"/perf-profiles/*.json "$output/perf-profiles/"
fi
if [[ -f "$work/package/VERSION" && -x "$work/package/dayan-sim" ]]; then
    mv -T -- "$work/package" "$stage/previous-package"
fi
mv -T -- "$package" "$work/package"
printf 'Simulator: %s/package/dayan-sim\nArchive: %s/%s\n' "$work" "$output" "$archive"
