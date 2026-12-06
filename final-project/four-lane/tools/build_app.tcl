# Run from an isolated build directory. Pass the new XSA and project source root.
if {$argc != 2} {error "Usage: xsct build_app.tcl design.xsa project_root"}
set xsa [file normalize [lindex $argv 0]]
set root [file normalize [lindex $argv 1]]
setws [file join [pwd] vitis_ws]
app create -name team3 -hw $xsa -proc ps7_cortexa9_0 -os standalone -template "Empty Application (C++)" -lang c++
set src [file join [pwd] vitis_ws team3 src]
foreach f {lab7_main.cpp MLP.h real_model_data.h} {file copy -force [file join $root $f] $src}
app build -name team3
if {![file exists [file join [pwd] vitis_ws team3 Debug team3.elf]]} {error "ELF missing"}
exit
