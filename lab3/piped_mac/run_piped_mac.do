# Headless Questa regression run for piped_mac
# Usage from a shell:
#   /usr/local/mentor/questasim/bin/vsim -c -do run_piped_mac.do

# Remove any stale generated work library state before rebuild.
if {[file exists work]} {
    file delete -force work
}

vlib work
vcom -2002 -explicit -work work hdl/piped_mac.vhd tb/piped_mac_tb.vhd
vsim -quiet work.piped_mac_tb
run -all
quit -f
