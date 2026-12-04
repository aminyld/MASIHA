# chip.tcl: pad ring + core, placement from gen_chip.py, supply wiring, signal routing
set PDK /home/claude/pdkdl/x/sky130A
set SC $PDK/libs.ref/sky130_fd_sc_hd
read_lef $SC/techlef/sky130_fd_sc_hd__nom.tlef
read_lef $SC/lef/sky130_fd_sc_hd.lef
read_lef io/sky130_fd_io.lef
read_lef io/sky130_ef_io.lef
read_lef neat_decoder.lef
read_verilog chip.v
link_design neat_chip
initialize_floorplan -die_area "0 0 4900 4900" -core_area "211 211 4689 4689" -site unithd
set f [open $PDK/libs.tech/openlane/sky130_fd_sc_hd/tracks.info]
set t [dict create]
foreach line [split [string trim [read $f]] "\n"] { lassign $line l d o p; dict set t $l $d [list $o $p] }
close $f
foreach l {li1 met1 met2 met3 met4 met5} {
  lassign [dict get $t $l X] xo xp; lassign [dict get $t $l Y] yo yp
  make_tracks $l -x_offset $xo -x_pitch $xp -y_offset $yo -y_pitch $yp
}
source place.tcl
source pdn.tcl
write_def chip_placed.def
set_routing_layers -signal met1-met5
set_global_routing_layer_adjustment met1-met5 0.3
global_route -congestion_iterations 50 -allow_congestion -verbose
set_thread_count 2
detailed_route -output_drc drt.rpt -verbose 1
write_def chip.def
write_db chip.odb
