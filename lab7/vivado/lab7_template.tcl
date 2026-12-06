# Entry point for the course starter from Vivado 2020.1.
set starter_dir [file dirname [file normalize [info script]]]
set ::origin_dir_loc $starter_dir
source [file join $starter_dir lab6_template.tcl]
unset ::origin_dir_loc

set design [get_files -quiet */conv_accelerator_bd.bd]
if {[llength $design] != 1} {error "Expected one accelerator block design"}
open_bd_design [lindex $design 0]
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
