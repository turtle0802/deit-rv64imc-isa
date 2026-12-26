read_ddc $env(RUN)/mapped/wallypipelinedcore.ddc
current_design [get_designs wallypipelinedcore__*]
link
set_zero_interconnect_delay_mode true
echo "#### GATE-ONLY WORST PATH"
report_timing -max_paths 1 -nosplit
echo "#### GATE-ONLY WORST PATH THROUGH MDU"
report_timing -through [get_pins -of_objects [get_cells -hier -filter "ref_name =~ mdu*"] -filter "pin_direction == out"] -max_paths 1 -nosplit
exit
