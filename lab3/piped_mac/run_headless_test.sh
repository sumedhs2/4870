#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"
LOG_FILE="${1:-piped_mac_headless_test.log}"

export PATH="/usr/local/mentor/questasim/bin:$PATH"
export LM_LICENSE_FILE="27008@io.ece.iastate.edu"
export MGLS_LICENSE_FILE="27008@io.ece.iastate.edu"
export SALT_LICENSE_SERVER="27008@io.ece.iastate.edu"

printf '== piped_mac headless regression test ==\n'

rm -f "$LOG_FILE"

if /usr/local/mentor/questasim/bin/vcom -2002 -explicit -work work -stats=none hdl/piped_mac.vhd tb/piped_mac_tb.vhd > "$LOG_FILE" 2>&1; then
    echo "[compile] OK"
else
    echo "[compile] FAIL"
    cat "$LOG_FILE"
    exit 1
fi

if /usr/local/mentor/questasim/bin/vsim -c work.piped_mac_tb -do "run -all; quit -f" >> "$LOG_FILE" 2>&1; then
    echo "[simulation] OK"
else
    echo "[simulation] FAIL"
    cat "$LOG_FILE"
    exit 1
fi

if grep -Eqi '\*\* Error|Error:|fatal|Assertion|failed' "$LOG_FILE"; then
    echo "[result] FAIL"
    echo "---- tail of output ----"
    tail -n 40 "$LOG_FILE"
    exit 1
fi

echo "[result] PASS"
echo "---- tail of output ----"
tail -n 40 "$LOG_FILE"
