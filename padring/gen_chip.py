#!/usr/bin/env python3
"""gen_chip.py: pad ring around the routed NEAT decoder core. Writes chip.v (netlist: pads, tie cells, core),
place.tcl (positions of every instance) and pdn.tcl (core supply ring, its connections to the core's straps, to the
supply pads and to the tie cells). Lengths in nm (DEF units 1000). The pad pitch is 125 um on all four sides."""
import json, math
info = json.load(open('core_info.json'))
W = H = 4900000; PITCH = 125000; S0 = 222000; NSLOT = 36; PWR = (8, 15, 20, 27)
CW = info['die'][2]; CH = info['die'][3]; MX0 = 1245680; MY0 = 1241000
GP = 'sky130_ef_io__gpiov2_pad_wrapped'; GW, GH = 80000, 210965; PW, PH = 75000, 197965
PADS = dict(vccd='sky130_ef_io__vccd_lvc_clamped_pad', vssd='sky130_ef_io__vssd_lvc_clamped_pad',
            vddio='sky130_ef_io__vddio_hvc_clamped_pad', vssio='sky130_ef_io__vssio_hvc_clamped_pad')
PTYPE = dict(N=('vccd', 'vssd', 'vccd', 'vssd'), S=('vssd', 'vccd', 'vssd', 'vccd'),
             W=('vddio', 'vssio', 'vddio', 'vssio'), E=('vssio', 'vddio', 'vssio', 'vddio'))
ORI = dict(N='R0', S='MX', W='R90', E='R270')
def ll(side, pos, h):                       # lower-left of a pad-ring cell at position pos along its side
    return dict(N=(pos, H - h), S=(pos, 0), W=(0, pos), E=(W - h, pos))[side]
inst = []                                   # (name, master, orient, x, y)
vlog = []                                   # verilog instance lines
# ---- signals: core pins in clockwise order, pad slots in clockwise order, best rotation
sig = {k: v for k, v in info['pins'].items() if v['use'] == 'SIGNAL'}
def tpar(side, c): return dict(N=c, E=W + (H - c), S=W + H + (W - c), W=2 * W + H + c)[side]
cp = []
for k, v in sig.items():
    l, a, b, c, e, x, y, o = v['ports'][0]
    side = ('N' if y > CH // 2 else 'S') if l == 'met2' else ('E' if x > CW // 2 else 'W')
    cp.append((tpar(side, MX0 + x if side in 'NS' else MY0 + y), k, side))
cp.sort()
slots = []
for side in 'NESW':
    for i in range(NSLOT):
        if i in PWR: continue
        pos = S0 + i * PITCH
        slots.append((tpar(side, pos + GW // 2), side, i, pos))
slots.sort()
P = 2 * (W + H); n = len(cp); assert n == len(slots) == 128
def cost(k): return sum(min((cp[j][0] - slots[(j + k) % n][0]) % P, (slots[(j + k) % n][0] - cp[j][0]) % P) for j in range(n))
k = min(range(n), key=cost)
padof = {}                                  # signal -> (inst, side, pos)
def vname(s): return s.replace('[', '_').replace(']', '')
for j in range(n):
    t, side, i, pos = slots[(j + k) % n]; name = cp[j][1]
    pn = 'pad_' + vname(name); x, y = ll(side, pos, GH)
    inst.append((pn, GP, ORI[side], x, y)); padof[name] = (pn, side, pos)
moved = sum(1 for j in range(n) if cp[j][2] != slots[(j + k) % n][1])
# ---- supply pads
ppads = []
for side in 'NESW':
    for q, i in enumerate(PWR):
        ty = PTYPE[side][q]; pos = S0 + i * PITCH; x, y = ll(side, pos, PH); pn = f'pad_{ty}_{side}{q}'
        inst.append((pn, PADS[ty], ORI[side], x, y)); vlog.append(f'  {PADS[ty]} {pn} ();'); ppads.append((pn, ty, side, pos))
# ---- corners and fillers
for cn, o, x, y in (('NE', 'R0', W - 200000, H - 204000), ('NW', 'MY', 0, H - 204000), ('SE', 'MX', W - 200000, 0), ('SW', 'R180', 0, 0)):
    inst.append((f'corner_{cn}', 'sky130_ef_io__corner_pad', o, x, y)); vlog.append(f'  sky130_ef_io__corner_pad corner_{cn} ();')
FILL = ((20000, 'sky130_ef_io__com_bus_slice_20um'), (10000, 'sky130_ef_io__com_bus_slice_10um'),
        (5000, 'sky130_ef_io__com_bus_slice_5um'), (1000, 'sky130_ef_io__com_bus_slice_1um'))
CONN = ('sky130_ef_io__connect_vcchib_vccd_and_vswitch_vddio_slice_20um', 'sky130_ef_io__connect_vdda_vddio_and_vssa_vssio_slice_20um')
nf = 0
for side in 'NESW':
    lo, hi = (200000, W - 200000) if side in 'NS' else (204000, H - 204000)
    cells = sorted([(S0 + i * PITCH, PW if i in PWR else GW) for i in range(NSLOT)])
    cur = lo; special = list(CONN)
    for pos, wdt in cells + [(hi, 0)]:
        gap = pos - cur
        while gap > 0:
            if special and gap >= 40000: w, m = 20000, special.pop(0)
            else: w, m = next((w, m) for w, m in FILL if w <= gap)
            x, y = ll(side, cur, PH); inst.append((f'fill_{side}_{nf}', m, ORI[side], x, y)); vlog.append(f'  {m} fill_{side}_{nf} ();')
            nf += 1; cur += w; gap -= w
        cur = pos + wdt
# ---- core supply ring (inner VCCD, outer VSSD); verticals met4, horizontals met5
mx1, my1 = MX0 + CW, MY0 + CH; RW = 20000
ring = {}
for net, off in (('VCCD', 40000), ('VSSD', 70000)):
    ring[net] = dict(wx=(MX0 - off - RW, MX0 - off), ex=(mx1 + off, mx1 + off + RW), sy=(MY0 - off - RW, MY0 - off), ny=(my1 + off, my1 + off + RW))
box = []; via = dict(M4M5_PR=[], M3M4_PR=[], M2M3_PR=[], M1M2_PR=[])      # (net, layer, x1, y1, x2, y2), via -> (net, x, y)
def varr(net, v, x1, y1, x2, y2, pitch, mrg):
    nx = max(1, (x2 - x1 - 2 * mrg) // pitch + 1); ny = max(1, (y2 - y1 - 2 * mrg) // pitch + 1)
    ox = (x1 + x2 - (nx - 1) * pitch) // 2; oy = (y1 + y2 - (ny - 1) * pitch) // 2
    for a in range(nx):
        for b in range(ny): via[v].append((net, ox + a * pitch, oy + b * pitch))
for net, r in ring.items():
    for xs in (r['wx'], r['ex']): box.append((net, 'met4', xs[0], r['sy'][0], xs[1], r['ny'][1]))
    for ys in (r['sy'], r['ny']): box.append((net, 'met5', r['wx'][0], ys[0], r['ex'][1], ys[1]))
    for xs in (r['wx'], r['ex']):
        for ys in (r['sy'], r['ny']): varr(net, 'M4M5_PR', xs[0], ys[0], xs[1], ys[1], 2000, 1000)
# core straps (met5, horizontal) to the ring verticals
stub_y = []
for sn, l, w, x1, y1, x2, y2 in info['straps']:
    if l != 'met5': continue
    net = 'VCCD' if sn == 'VPWR' else 'VSSD'; r = ring[net]; y = MY0 + y1; stub_y.append(y)
    box.append((net, 'met5', r['wx'][0], y - w // 2, MX0 + x1 + 2000, y + w // 2)); varr(net, 'M4M5_PR', r['wx'][0], y - w // 2, r['wx'][1], y + w // 2, 2000, 1000)
    box.append((net, 'met5', MX0 + x2 - 2000, y - w // 2, r['ex'][1], y + w // 2)); varr(net, 'M4M5_PR', r['ex'][0], y - w // 2, r['ex'][1], y + w // 2, 2000, 1000)
# supply pads on the north and south sides to the ring horizontals: met3 patches on the pad's pins, met4 stub
for pn, ty, side, pos in ppads:
    if ty not in ('vccd', 'vssd'): continue
    net = ty.upper(); r = ring[net]; x1, x2 = pos + 500, pos + 74700
    if side == 'S': e = PH; ya, yb = e + 1000, r['sy'][1]; m3 = (e - 500, e + 6000); ov = (r['sy'][0], r['sy'][1])
    else: e = H - PH; ya, yb = r['ny'][0], e - 1000; m3 = (e - 6000, e + 500); ov = (r['ny'][0], r['ny'][1])
    box.append((net, 'met4', x1, ya, x2, yb)); varr(net, 'M4M5_PR', x1, ov[0], x2, ov[1], 2000, 1000)
    for fa, fb in ((pos + 500, pos + 24500), (pos + 50755, pos + 74700)):
        box.append((net, 'met3', fa, m3[0], fb, m3[1]))
        if side == 'S': varr(net, 'M3M4_PR', fa, e + 1000, fb, e + 6000, 1000, 500)
        else: varr(net, 'M3M4_PR', fa, e - 6000, fb, e - 1000, 1000, 500)
# ---- tie cells between the ring verticals, four on the west and four on the east
ties = []
def free_y(y):
    while any(abs(y + d - s) < 4000 for s in stub_y for d in (0, 2720)): y += 1000
    return y
for sx, cx, vx, gx in (('W', 1180000, 1190000, 1170000), ('E', 3718000, 3708000, 3730000)):
    for q, y in enumerate((1500000, 2100000, 2800000, 3400000)):
        y = free_y(y); tn = f'tie_{sx}{q}'; ties.append((tn, cx, y))
        inst.append((tn, 'sky130_fd_sc_hd__conb_1', 'R0', cx, y)); vlog.append(f'  sky130_fd_sc_hd__conb_1 {tn} (.HI(hi_{sx}{q}), .LO(lo_{sx}{q}));')
        box.append(('VCCD', 'met1', min(cx, vx - 500), y + 2480, max(cx + 1380, vx + 500), y + 2960))
        box.append(('VSSD', 'met1', min(cx, gx - 500), y - 240, max(cx + 1380, gx + 500), y + 240))
        for v in ('M1M2_PR', 'M2M3_PR', 'M3M4_PR'):
            via[v].append(('VCCD', vx, y + 2720)); via[v].append(('VSSD', gx, y))
# ---- netlist
def center(side, pos, wdt, h): x, y = ll(side, pos, h); return (x + wdt // 2, y + h // 2) if side in 'NS' else (x + h // 2, y + wdt // 2)
buses = {}
for name in sig:
    b = name.split('[')[0]; buses.setdefault(b, 0)
    if '[' in name: buses[b] = max(buses[b], int(name.split('[')[1][:-1]) + 1)
V = ['// GENERATED by gen_chip.py: the NEAT decoder core in a ring of sky130_fd_io pads', 'module neat_chip ();']
for b, wdt in sorted(buses.items()): V.append(f'  wire {"[%d:0] " % (wdt - 1) if wdt else ""}{b};')
V.append('  wire ' + ', '.join(f'hi_{t[0][4:]}, lo_{t[0][4:]}' for t in ties) + ';')
for name, v in sorted(sig.items()):
    pn, side, pos = padof[name]; c = center(side, pos, GW, GH)
    t = min(ties, key=lambda t: abs(t[1] - c[0]) + abs(t[2] - c[1]))[0][4:]; hi, lo = f'hi_{t}', f'lo_{t}'
    th, tl = f'th_{vname(name)}', f'tl_{vname(name)}'
    if v['dir'] == 'INPUT': dm, oe, inp, io = f'{{{lo}, {lo}, {hi}}}', hi, lo, f'.IN({name}), .OUT({lo})'
    else: dm, oe, inp, io = f'{{{hi}, {hi}, {lo}}}', lo, hi, f'.OUT({name})'
    V.append(f'  wire {th}, {tl};')
    V.append(f'  {GP} {pn} ({io}, .OE_N({oe}), .DM({dm}), .INP_DIS({inp}), .IB_MODE_SEL({lo}), .VTRIP_SEL({lo}), .SLOW({lo}), '
             f'.HLD_OVR({lo}), .ANALOG_EN({lo}), .ANALOG_SEL({lo}), .ANALOG_POL({lo}), .ENABLE_VDDIO({hi}), .TIE_HI_ESD({th}), '
             f'.TIE_LO_ESD({tl}), .ENABLE_H({th}), .ENABLE_VDDA_H({th}), .HLD_H_N({th}), .ENABLE_INP_H({tl}), .ENABLE_VSWITCH_H({tl}));')
V += vlog
V.append('  neat_decoder core (' + ', '.join(f'.{b}({b})' for b in sorted(buses)) + ');')
V.append('endmodule')
open('chip.v', 'w').write('\n'.join(V) + '\n')
inst.append(('core', 'neat_decoder', 'R0', MX0, MY0))
T = ['set block [ord::get_db_block]', 'proc pl {n o x y} { set i [$::block findInst $n]; $i setOrient $o; $i setLocation $x $y; $i setPlacementStatus FIRM }']
T += [f'pl {{{n}}} {o} {x} {y}' for n, m, o, x, y in inst]
open('place.tcl', 'w').write('\n'.join(T) + '\n')
Pd = ['set block [ord::get_db_block]', 'set tech [ord::get_db_tech]']
for net, st in (('VCCD', 'POWER'), ('VSSD', 'GROUND')):
    Pd += [f'set n [$block findNet {net}]', f'if {{$n == "NULL"}} {{ set n [odb::dbNet_create $block {net}] }}', '$n setSpecial', f'$n setSigType {st}', 'set sw [odb::dbSWire_create $n ROUTED]']
    Pd += [f'odb::dbSBox_create $sw [$tech findLayer {l}] {x1} {y1} {x2} {y2} STRIPE' for nn, l, x1, y1, x2, y2 in box if nn == net]
    for v, pts in via.items():
        Pd.append(f'set v [$tech findVia {v}]')
        Pd.append('foreach {x y} {' + ' '.join(f'{x} {y}' for nn, x, y in pts if nn == net) + '} { odb::dbSBox_create $sw $v $x $y STRIPE }')
open('pdn.tcl', 'w').write('\n'.join(Pd) + '\n')
json.dump(dict(W=W, H=H, pitch=PITCH, core=(MX0, MY0, mx1, my1), n_inst=len(inst), signals=n, power_pads=len(ppads), fillers=nf,
               side_changed=moved, ring=ring, pads={k: v for k, v in padof.items()}), open('chip_info.json', 'w'))
print('instances', len(inst), 'signal pads', n, 'supply pads', len(ppads), 'fillers', nf, 'pins on another side than their pad', moved,
      'boxes', len(box), 'vias', {k: len(v) for k, v in via.items()})
