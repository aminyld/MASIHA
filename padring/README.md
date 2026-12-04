# Pad ring around the routed core

Scripts behind section 5.4 of the description. They are not part of the circuit or of the challenge's flow, and
their paths are those of the computer they ran on.

1. `parse_core.py <routed DEF of the core>` reads the pins, the die and the supply straps of the routed core and
   writes an abstract LEF of it.
2. `gen_chip.py` places 128 signal pads, 16 supply pads, the corner cells and the fill cells at a pitch of 125 µm,
   pairs every port with a pad in the order of the core's edge, and writes the netlist (`chip.v`), the placement
   and the supply wiring: two rings around the core, their connections to the core's straps, to the supply pads
   and to eight tie cells.
3. `chip.tcl` (OpenROAD) reads these, routes the 400 nets and writes the DEF.
4. `def2gds.py` and `render.py` (KLayout) merge the cell layouts into a GDS and draw the pictures in `docs/`.

Not checked: design rules, layout against schematic, timing through the pads, electrostatic protection.
