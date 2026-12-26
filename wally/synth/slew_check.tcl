read_ddc $env(RUN)/mapped/wallypipelinedcore.ddc
current_design [get_designs wallypipelinedcore__*]
link
report_timing -max_paths 1 -nosplit -transition_time -capacitance -nets -input_pins -significant_digits 2
echo "#### MAX TRANSITION / CAPACITANCE VIOLATORS"
report_constraint -all_violators -max_transition -max_capacitance -nosplit
exit
