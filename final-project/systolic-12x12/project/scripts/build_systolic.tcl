set dir [file dirname [file normalize [info script]]]
if {![info exists ::env(SYSTOLIC_CLOCK_MHZ)]} {set ::env(SYSTOLIC_CLOCK_MHZ) 50}
set ::env(LAB7_ARRAY_SIZE) 12
set ::origin_dir_loc [file join $dir .. vivado]
source [file join $::origin_dir_loc lab6_template.tcl]
unset ::origin_dir_loc
source [file join $dir build_lab7_int8_dma.tcl]
close_bd_design [current_bd_design]
source [file join $dir synthesize_implement_int8_dma.tcl]

set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup] != 1 || [llength $hold] != 1} {error "Missing post-route timing paths"}
set report_dir [file join [pwd] build_reports]
report_timing -delay_type max -max_paths 10 -file [file join $report_dir critical_paths.rpt]
set label experimental
if {[get_property SLACK $setup] >= 0 && [get_property SLACK $hold] >= 0} {set label timed}
puts "SYSTOLIC_TIMING $label [get_property SLACK $setup] [get_property SLACK $hold]"
set xsa [file join $report_dir systolic12_$::env(SYSTOLIC_CLOCK_MHZ)_$label.xsa]
write_hw_platform -fixed -include_bit -force -file $xsa
puts "SYSTOLIC_XSA $xsa"
