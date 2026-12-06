# Entry point for the course starter from Vivado 2020.1.
set starter_dir [file dirname [file normalize [info script]]]
set ::origin_dir_loc $starter_dir
source [file join $starter_dir lab6_template.tcl]
unset ::origin_dir_loc

set design [get_files -quiet */conv_accelerator_bd.bd]
if {[llength $design] != 1} {error "Expected one accelerator block design"}
open_bd_design [lindex $design 0]
set ps [get_bd_cells processing_system7_0]
set_property CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ 200 $ps
set fclk_mhz [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ $ps]
puts "LAB7_ACTUAL_FCLK_MHZ $fclk_mhz"
if {abs($fclk_mhz - 200.0) > 0.01} {error "PS did not generate 200 MHz"}
validate_bd_design
save_bd_design
generate_target all $design
add_files -norecurse [make_wrapper -files $design -top]
set_property top conv_accelerator_bd_wrapper [get_filesets sources_1]

# DDR and FIXED_IO come from the PS7 block. The starter XDC contains
# standalone PL pin-bank settings and an external ACLK port constraint.
set legacy_xdc [get_files -quiet *zedboard.xdc]
set_property USED_IN_SYNTHESIS false $legacy_xdc
set_property USED_IN_IMPLEMENTATION false $legacy_xdc
update_compile_order -fileset sources_1
