#!/usr/bin/env bash
# Configures with the answers of CMake's compiler checks from an earlier run
# (tools/ci/cmake_probe_cache.py).
#
# Without stored answers it configures from nothing and stores them. Stored answers may only save
# time, so it then configures once more with them and compares what the two would build. If that
# differs it deletes the answers and exits with 3. It always leaves the folder that was configured
# from nothing.
#
# usage: configure.sh <answers file> <build folder> <cmake arguments>
set -euo pipefail

answers=$1 build=$2
shift 2
tools=$(dirname "${BASH_SOURCE[0]}")
preload=$answers
if command -v cygpath > /dev/null; then
    preload=$(cygpath -m "$answers")
fi

if [ -s "$answers" ]; then
    exec cmake -C "$preload" -S . -B "$build" "$@"
fi

if command -v python > /dev/null && python --version > /dev/null 2>&1; then py=python; else py=python3; fi
# The folder may hold restored files already, which the second configure doesn't get.
restored=$build.restored.txt
mkdir -p "$build"
(cd "$build" && find . -type f) > "$restored"
cmake -S . -B "$build" "$@"
"$py" -B "$tools/../ci/cmake_probe_cache.py" "$build/CMakeCache.txt" "$answers"

echo "Configuring again with the stored answers, to compare"
status=0
mv "$build" "$build.fresh"
if ! cmake -C "$preload" -S . -B "$build" "$@" > "$build.log" 2>&1 ||
    ! "$py" -B "$tools/compare_configures.py" "$build.fresh" "$build" "$restored"; then
    tail -n 20 "$build.log"
    echo "::error::CMake's stored answers change what is built (tools/ci/cmake_probe_cache.py)"
    rm -f "$answers"
    status=3
fi
rm -rf "$build" "$build.log" "$restored"
mv "$build.fresh" "$build"
exit $status
