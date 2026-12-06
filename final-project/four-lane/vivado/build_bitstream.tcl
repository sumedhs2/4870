set run_dir [file dirname [file normalize [info script]]]
source [file join $run_dir lab7_template.tcl]

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs impl_1]]]} {
    error "Implementation did not generate a bitstream. Check impl_1/runme.log."
}
open_run impl_1
report_utilization -file [file join $run_dir lab7_utilization.rpt]
report_timing_summary -file [file join $run_dir lab7_timing.rpt]
set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup] != 1 || [llength $hold] != 1} {
    error "200 MHz timing paths are missing"
}
puts "LAB7_EXPERIMENTAL_SETUP_SLACK [get_property SLACK $setup]"
puts "LAB7_EXPERIMENTAL_HOLD_SLACK [get_property SLACK $hold]"
report_timing -delay_type max -max_paths 10 -file [file join $run_dir lab7_200mhz_critical_paths.rpt]

# Keep the 200 MHz bitstream for experimentation even if it misses timing.
write_hw_platform -fixed -include_bit -force -file [file join $run_dir lab7_200mhz_experimental.xsa]
