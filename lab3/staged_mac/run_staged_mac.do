# Headless Questa regression run for staged_mac
# Usage from a shell:
#   /usr/local/mentor/questasim/bin/vsim -c -do run_staged_mac.do

if {[file exists work]} {
    file delete -force work
}

vlib work
vcom -2002 -explicit -work work hdl/staged_mac.vhd tb/staged_mac_tb.vhd
vsim -quiet work.staged_mac_tb
run 1000

