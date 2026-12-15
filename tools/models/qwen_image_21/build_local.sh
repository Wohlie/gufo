#!/usr/bin/env bash
# Ubuntu 24.04 x86-64, host ROCm 7.2.0. Pass specific Ninja targets to
# narrow the build, e.g. build_local.sh gufo_rust_cargo or build_local.sh gufo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
build=${QWEN21_BUILD_DIR:-$PWD/build/qi21}
deps="$PWD/build/qi21/deps"
rocm=/opt/rocm-7.2.0
host=x86_64-unknown-linux-gnu
rust="$deps/rust-1.100.1"
mkdir -p "$deps" "$build/tmp"
export TMPDIR="$build/tmp" CARGO_HOME="$deps/cargo-home" CCACHE_DIR="$build/ccache"
export PATH="$rust/bin:$rocm/bin:$PATH"
export PKG_CONFIG_PATH="$deps${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-8}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-$CMAKE_BUILD_PARALLEL_LEVEL}

fetch() {
    local url=$1 sha=$2 file="$deps/${1##*/}"
    if [[ ! -f $file ]]; then
        curl --fail --silent --show-error --location --proto '=https' "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | sha256sum --check
}

# Pinned components from Rust's channel-rust-1.100.1 manifest. Unpack only
# the component payloads: no rustup installation, profile edits or ldconfig.
rust_component() {
    local archive="$1-1.100.1-$host" component=$1
    if [[ $component == rust-std ]]; then component="rust-std-$host"; fi
    fetch "https://static.rust-lang.org/dist/2026-11-27/$archive.tar.xz" "$2"
    tar -xf "$deps/$archive.tar.xz" -C "$rust" --strip-components=2 \
        --exclude=manifest.in "$archive/$component"
}
if [[ ! -f $rust/.ready ]]; then
    mkdir -p "$rust"
    rust_component rustc e8e8f0a79da23a7526aea34f2da59e96ea8f51e4ef5e5a3831f71f41e63a495e
    rust_component rust-std 27c6ff8ce7d6a968dc98c74e0c214a92a1e7b61d7c2b027189040bc649a4bdc1
    rust_component cargo f0a81f7ea2e3238e85fadb3b9f5bc03111ed368697a04dd350567f6ed836d638
    touch "$rust/.ready"
fi

# Ubuntu Noble's matching header and runtime packages. Relocate only the
# Opus pkg-config prefix; ICU and libwebp still use the host paths.
if [[ ! -f $deps/opus.pc ]]; then
    opus=https://archive.ubuntu.com/ubuntu/pool/main/o/opus
    fetch "$opus/libopus0_1.4-1build1_amd64.deb" 6d8da32a832e655c9603543b47a0bc90c6f60bdee0c00fe7499bd50acad566cf
    fetch "$opus/libopus-dev_1.4-1build1_amd64.deb" 0e45f9bfc068f27d2a41a0aa8c54fb85beadc7ecbe60fd16ae4f2707909f8d66
    for package in libopus0 libopus-dev; do
        dpkg-deb -x "$deps/${package}_1.4-1build1_amd64.deb" "$deps/opus"
    done
    sed 's|^prefix=/usr$|prefix=${pcfiledir}/opus/usr|' \
        "$deps/opus/usr/lib/x86_64-linux-gnu/pkgconfig/opus.pc" > "$deps/opus.pc.part"
    mv "$deps/opus.pc.part" "$deps/opus.pc"
fi

cargo fetch --locked --target "$host"
export CARGO_NET_OFFLINE=true
revision=$(git describe --tags --always --long --abbrev=40 --dirty)
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DGUFO_REVISION="$revision" \
    -DBUILD_TESTING=ON -DGUFO_EXTENSIONS=qwen_image_21 -DGUFO_BUILD_XRT_MODULE=OFF \
    -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151
if (( $# == 0 )); then
    set -- gufo qwen_image_21_weights_test qwen_image_21_test qwen_image_21_lora_test \
        qwen_image_21_weight_upload_test qwen_image_21_kernel_test qwen_image_21_probe
fi
cmake --build "$build" --target "$@"
