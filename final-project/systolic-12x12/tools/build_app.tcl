if {$argc != 2} {error "Usage: xsct build_app.tcl design.xsa source_root"}
set xsa [file normalize [lindex $argv 0]]
set src_root [file normalize [lindex $argv 1]]
setws [file join [pwd] vitis_ws]
app create -name systolic12 -hw $xsa -proc ps7_cortexa9_0 -os standalone -template "Empty Application" -lang c
set dst [file join [pwd] vitis_ws systolic12 src]
foreach f {lab7_bringup.c lab7_hw.h real_model_data.h mobilenet_block.inc} {
    file copy -force [file join $src_root software $f] $dst
}
app build -name systolic12
if {![file exists [file join [pwd] vitis_ws systolic12 Debug systolic12.elf]]} {error "ELF missing"}
exit
