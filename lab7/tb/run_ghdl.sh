#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work"/work-obj08.cf "$work"/conv_accelerator_tb "$work"/*.o; rmdir "$work"' EXIT
cd "$work"
for unit in axis_utils bram_slice_fetcher index_gen mac_stream_provider conv_mac dequantization output_storage conv_accelerator
do
    ghdl -a --std=08 "$root/hdl/$unit.vhd"
done
ghdl -a --std=08 "$root/tb/conv_accelerator_tb.vhd"
ghdl -r --std=08 conv_accelerator_tb --assert-level=error --ieee-asserts=disable-at-0
