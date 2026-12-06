#!/usr/bin/env bash
# Run only on an assigned rack host. Capture result over JTAG.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: bash tools/test_rack.sh design.xsa app.elf" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
xsa=$(realpath "$1")
elf=$(realpath "$2")
if who | grep -v "^$(id -un)[[:space:]]" | grep -q .; then
    echo "Another user is logged in to this rack host" >&2
    exit 1
fi
if ss -Hlt 'sport = :3121' | grep -q .; then
    echo "JTAG server already active" >&2
    exit 1
fi
work=$(mktemp -d)
cd "$work"
unzip -q "$xsa"
set -- ./*.bit
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "Expected one bitstream in XSA" >&2
    exit 1
fi
bitstream=$(realpath "$1")
touch server_start
setsid /remote/Xilinx/2020.1/Vivado/2020.1/bin/hw_server -s tcp:127.0.0.1:3121 > hw_server.log 2>&1 &
server=$!
finish() {
    kill -- -"$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    if ! ss -Hlt 'sport = :3121' | grep -q . &&
       ! who | grep -v "^$(id -un)[[:space:]]" | grep -q .; then
        for lock in /tmp/digilent-adept2-{mtx-dvtbl,mtx-dvtopn,mtx-ftdevcmg,mtx-otinit,shm-dvtbl,shm-dvtopn,shm-ftdevcmg,shm-ftdmgr}; do
            if [ -O "$lock" ] && [ -f "$lock" ] && [ ! -L "$lock" ] && [ "$lock" -nt server_start ]; then
                rm -- "$lock"
            fi
        done
    fi
}
trap finish EXIT
sleep 2
kill -0 "$server" || { cat hw_server.log; exit 1; }
export PATH=/remote/Xilinx/2020.1/Vitis/2020.1/gnu/aarch32/lin/gcc-arm-none-eabi/bin:$PATH
timeout 112 /remote/Xilinx/2020.1/Vitis/2020.1/bin/xsct "$root/tools/run_board.tcl" "$bitstream" "$work/ps7_init.tcl" "$elf"
