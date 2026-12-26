#!/bin/sh -e

# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# Prepares an Ubuntu 24.04 machine that has uv and builds Lichii with a compiler cache that every checkout
# on the machine shares.
#
#   tools/dev-build.sh                 install what is missing, configure, build `tests`
#   tools/dev-build.sh lichii tests    the same for these targets (`all` builds everything)
#   tools/dev-build.sh --deps          only install packages, CMake and Qt
#
# BUILD_DIR (build), CC and CXX (gcc-13 and g++-13, as in CI) and JOBS change the defaults.
# CMAKE_ARGS adds options to the first configure.

root=$(cd "$(dirname "$0")/.." && pwd)
build=${BUILD_DIR:-$root/build}
CC=${CC:-gcc-13}
CXX=${CXX:-g++-13}
qt_version=6.8.3
qt=$HOME/Qt/$qt_version/gcc_64
PATH=$HOME/.local/bin:$PATH
export PATH

# build-check.yml's list, so a build here finds the libraries that CI finds.
packages="autoconf gcc-13 g++-13 git glslang-tools libglu1-mesa-dev libegl-dev
    libdbus-1-dev libfontconfig1-dev libwayland-dev libxkbcommon-dev
    libpulse-dev libtool libudev-dev libxkbcommon-x11-0
    libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxfixes-dev libxi-dev libxss-dev libxtst-dev
    mesa-common-dev mold nasm ninja-build
    libavfilter-dev libavcodec-dev libswscale-dev pkg-config zlib1g-dev
    libva-dev libvdpau-dev spirv-tools spirv-headers libusb-1.0-0-dev
    libopus-dev libasound2-dev ccache mesa-vulkan-drivers
    libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1
    libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1
    libdecor-0-dev libdrm-dev libgbm-dev libgles-dev libibus-1.0-dev
    libjack-jackd2-dev libpipewire-0.3-dev libsndio-dev libx11-xcb-dev"

install_deps() {
    # shellcheck disable=SC2086
    if ! states=$(dpkg-query -W -f='${db:Status-Status}\n' $packages 2>/dev/null) ||
        echo "$states" | grep -qvx installed; then
        sudo apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
            $packages >/dev/null
    fi
    # Ubuntu 24.04 has CMake 3.28; Lichii needs 3.31.
    if ! cmake --version 2>/dev/null |
        awk 'NR == 1 { split($3, v, "."); new = v[1] > 3 || v[2] >= 31 } END { exit !new }'; then
        uv tool install -q 'cmake>=3.31,<4.3'
        hash -r
    fi
    if [ ! -d "$qt/lib/cmake/Qt6" ]; then
        # aqt also writes a log into the working directory.
        log=$(mktemp)
        (cd "${TMPDIR:-/tmp}" && uvx -q --from aqtinstall aqt install-qt linux desktop \
            "$qt_version" linux_gcc_64 -m qtimageformats -O "$HOME/Qt" >"$log" 2>&1) ||
            { cat "$log"; exit 1; }
    fi
}

install_deps
[ "$1" = --deps ] && exit 0

# Relative paths let checkouts in different folders share objects.
export CCACHE_BASEDIR="$root" CCACHE_NOHASHDIR=true CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-10G}"

if [ ! -f "$build/build.ninja" ]; then
    # shellcheck disable=SC2086
    cmake -S "$root" -B "$build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC" \
        -DCMAKE_CXX_COMPILER="$CXX" \
        -DBUILD_TESTING=ON \
        -DLICHII_TESTS=ON \
        -DDYNARMIC_TESTS=ON \
        -DENABLE_QT=ON \
        -DENABLE_QT_TRANSLATION=ON \
        -DLICHII_CMD=ON \
        -DLICHII_ROOM=OFF \
        -DLICHII_ROOM_STANDALONE=OFF \
        -DLICHII_USE_BUNDLED_QT=OFF \
        -DCMAKE_PREFIX_PATH="$qt" \
        -DLICHII_USE_BUNDLED_SDL3=ON \
        -DVulkanHeaders_FORCE_BUNDLED=ON \
        -DVulkanUtilityLibraries_FORCE_BUNDLED=ON \
        -DUSE_FASTER_LINKER=ON \
        -DUSE_CCACHE=ON \
        $CMAKE_ARGS
fi

[ $# -gt 0 ] || set -- tests
exec cmake --build "$build" --parallel "${JOBS:-$(nproc)}" --target "$@"

