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
foreach delay_type {max min} {
    set path [get_timing_paths -delay_type $delay_type -max_paths 1]
    if {[llength $path] != 1 || [get_property SLACK $path] < 0} {
        error "No timed path or timing violation for $delay_type. Check lab7_timing.rpt."
    }
}
write_hw_platform -fixed -include_bit -force -file [file join $run_dir lab7_template.xsa]
