read_ddc $env(RUN)/mapped/wallypipelinedcore.ddc
current_design [get_designs wallypipelinedcore__*]
link
if {[sizeof_collection [all_clocks]] == 0} {create_clock -period 3.333 [get_ports clk]}
set srams [get_cells -hier -filter "ref_name =~ SRAM*"]
set_false_path -to   [get_pins -of_objects $srams -filter "pin_direction == in"]
set_false_path -from [get_pins -of_objects $srams -filter "pin_direction == out"]
set_false_path -through [get_pins hzu/*]
foreach {name pat} {MUL_E_STAGE *mdu.mdu/mul/PP* XQMAC8_E_STAGE *xqmac8/lane*} {
  set regs [get_cells -hier -filter "is_sequential == true && full_name =~ $pat"]
  echo "#### $name regs=[sizeof_collection $regs]"
  if {[sizeof_collection $regs] > 0} {
    set dpins [get_pins -of_objects $regs -filter "name == D"]
    report_timing -to $dpins -max_paths 1 -nosplit
  }
}
exit
