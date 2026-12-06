if {$argc != 3} {error "Expected bitstream, PS initialization script and ELF"}
lassign $argv bitstream ps_init elf
set sym [exec arm-none-eabi-nm $elf | grep { systolic_report$}]
set report_addr 0x[lindex $sym 0]
connect -url tcp:127.0.0.1:3121
puts [targets]
targets -set -filter {name =~ "*Cortex-A9*#0"}
rst -system
after 1200
fpga -file $bitstream
targets -set -filter {name =~ "*Cortex-A9*#0"}
source $ps_init
ps7_init
ps7_post_config
dow $elf
con
targets -set -filter {name == "APU"}
for {set i 0} {$i < 76} {incr i} {
    after 1000
    if {[catch {mrd -value $report_addr 33} words]} {
        if {$i == 0} {puts "Read status failed: $words"}
        continue
    }
    if {[lindex $words 0] != 0x53595331} {continue}
    set state [lindex $words 1]
    if {$state == 4 || $state >= 0xe0} {
        puts "BOARD_REPORT [format 0x%x $state] [lrange $words 2 4]"
        for {set j 0} {$j < 3} {incr j} {
            set first [expr {5 + 8*$j}]
            puts "BOARD_IMAGE [expr {$j+1}] [lrange $words $first [expr {$first+7}]]"
        }
        puts "BOARD_BOTTLENECK [lrange $words 29 32]"
        disconnect
        if {$state != 4} {error "On-board validation failed"}
        exit
    }
    if {$i % 4 == 0} {puts "BOARD_PROGRESS $state [lrange $words 2 4]"}
}
disconnect
error "Timed out waiting for the 12x12 report"
