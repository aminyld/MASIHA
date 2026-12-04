# klayout -zz -r render.py -rd gds=<gds> -rd png=<png> -rd w=<px> [-rd box="x1,y1,x2,y2" in um]
# Layout picture on a black background with a fixed set of layers (sky130 GDS numbers), lowest layer first.
import pya
LAYERS = (('64/20', '#10301c', 5), ('65/20', '#1f7a3a', 0), ('66/20', '#d23c3c', 0), ('67/20', '#b9772e', 0), ('68/20', '#2f6bff', 0),
          ('69/20', '#c23cff', 0), ('70/20', '#22c7b8', 0), ('71/20', '#ff8a1e', 0), ('72/20', '#ffd23a', 0), ('76/20', '#e8e8e8', 2))
lv = pya.LayoutView()
lv.load_layout(gds, False)
lv.set_config('background-color', '#000000'); lv.set_config('grid-visible', 'false'); lv.set_config('text-visible', 'false')
lv.clear_layers()
for src, col, dp in LAYERS:
    lp = pya.LayerProperties(); lp.source = src; c = int(col[1:], 16); lp.fill_color = c; lp.frame_color = c; lp.dither_pattern = dp; lp.width = 0
    lv.insert_layer(lv.end_layers(), lp)
lv.max_hier()
if 'box' in dir():
    a = list(map(float, box.split(','))); lv.zoom_box(pya.DBox(*a))
else: lv.zoom_fit()
b = lv.box(); wpx = int(w); hpx = int(wpx * b.height() / b.width())
lv.save_image(png, wpx, hpx)
print('saved', png, wpx, hpx)
