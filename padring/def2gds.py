# klayout -zz -r def2gds.py -rd deff=<def> -rd top=<top cell> -rd lefs="a.lef b.lef" -rd gds="a.gds b.gds" -rd out=<out.gds>
# DEF + LEF abstracts -> layout; the cell abstracts are replaced by the cell layouts of the GDS files.
import pya
T = '/home/claude/pdkdl/x/sky130A/libs.tech/klayout/tech/'
opt = pya.LoadLayoutOptions(); cfg = opt.lefdef_config
cfg.map_file = T + 'sky130A.map'; cfg.lef_files = lefs.split(); cfg.read_lef_with_def = False
cfg.produce_pins = False; cfg.produce_labels = False; cfg.produce_obstructions = False; cfg.produce_blockages = False
cfg.produce_cell_outlines = False; cfg.produce_regions = False; cfg.produce_placement_blockages = False
ly = pya.Layout(); ly.read(deff, opt)
topc = ly.cell(top)
for c in ly.each_cell():
    if c.cell_index() != topc.cell_index() and not c.name.startswith('VIA_') and not c.name.startswith('via'): c.clear()
for g in gds.split(): ly.read(g)
o = pya.Layout(); o.dbu = ly.dbu; t = o.create_cell(top); t.copy_tree(topc)
missing = [c.name for c in o.each_cell() if c.is_empty()]
print('cells', o.cells(), 'empty', len(missing), missing[:8])
o.write(out)
