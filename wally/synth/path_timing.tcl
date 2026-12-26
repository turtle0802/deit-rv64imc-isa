read_ddc $env(RUN)/mapped/wallypipelinedcore.ddc
current_design [get_designs wallypipelinedcore__*]
link
if {[sizeof_collection [all_clocks]] == 0} {create_clock -period 3.333 [get_ports clk]}
set srams [get_cells -hier -filter "ref_name =~ SRAM*"]
set_false_path -to   [get_pins -of_objects $srams -filter "pin_direction == in"]
set_false_path -from [get_pins -of_objects $srams -filter "pin_direction == out"]
set_false_path -through [get_pins hzu/*]
proc rto {name col} {
  if {[sizeof_collection $col] == 0} { echo "#### $name : none"; return }
  echo "#### $name"
  report_timing -to $col -max_paths 1 -nosplit
}
proc rthru {name cells} {
  if {[sizeof_collection $cells] == 0} { echo "#### $name : none"; return }
  echo "#### $name"
  report_timing -through [get_pins -of_objects $cells -filter "pin_direction == out"] -max_paths 1 -nosplit
}
echo "#### WORST DATAPATH (no SRAM, no stall/flush)"
report_timing -max_paths 1 -nosplit
rto   "MUL E-STAGE (existing multiplier PP regs)" [get_cells -hier -filter "is_sequential == true && full_name =~ *mdu.mdu/mul/*"]
rto   "XQMAC8 E-STAGE (8 int8 multipliers)"       [get_cells -hier -filter "is_sequential == true && full_name =~ *xqmac8/*"]
rthru "XQMAC8 M-STAGE (adder tree)"               [get_cells -hier -filter "ref_name =~ xqmac8*"]
rthru "MUL M-STAGE (ProdM)"                       [get_cells -hier -filter "ref_name =~ mul_*"]
rthru "XREQUANT (round/saturate)"                 [get_cells -hier -filter "ref_name =~ xrequant*"]
rthru "HWLOOP"                                    [get_cells -hier -filter "ref_name =~ hwloop*"]
exit
