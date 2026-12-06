set here [file dirname [file normalize [info script]]]
open_checkpoint [file join $here lab6_template lab6_template.runs impl_1 conv_accelerator_bd_wrapper_postroute_physopt.dcp]
set mac_regs [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ */g_mac*/*}]
puts "LAB7_MAC_REG_COUNT [llength $mac_regs]"
if {[llength $mac_regs] == 0} {error "MAC registers not found"}
set paths [get_timing_paths -from $mac_regs -to $mac_regs -delay_type max -max_paths 1]
if {[llength $paths] == 0} {error "No internal MAC path found"}
puts "LAB7_MAC_SETUP_SLACK [get_property SLACK $paths]"
report_timing -from $mac_regs -to $mac_regs -delay_type max -max_paths 10 -file [file join $here lab7_200mhz_mac_paths.rpt]
