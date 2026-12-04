#!/usr/bin/env python3
"""parse_core.py <routed core DEF>: pins, die and power straps of the routed core -> core_info.json and an abstract
LEF neat_decoder.lef (signal pins as placed, power pins = the straps, every routing layer blocked over the core)."""
import re, sys, json
f = open(sys.argv[1], errors='replace')
units = die = None; pins = {}; straps = []; sect = None; buf = ''; cur = None
for line in f:
    s = line.strip()
    if s.startswith('UNITS DISTANCE MICRONS'): units = int(s.split()[3])
    elif s.startswith('DIEAREA'):
        n = list(map(int, re.findall(r'-?\d+', s))); die = n[:4]
    elif re.match(r'PINS \d+', s): sect = 'PINS'; buf = ''
    elif s == 'END PINS':
        for ent in buf.split(' ;'):
            m = re.search(r'-\s+(\S+)\s+\+ NET (\S+)', ent)
            if not m: continue
            name = m.group(1); d = re.search(r'DIRECTION (\w+)', ent); u = re.search(r'USE (\w+)', ent)
            ports = re.findall(r'LAYER (\w+) \( (-?\d+) (-?\d+) \) \( (-?\d+) (-?\d+) \)\s*\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \) (\w+)', ent)
            pins[name] = dict(dir=d.group(1) if d else '', use=u.group(1) if u else 'SIGNAL',
                              ports=[(l, int(a), int(b), int(c), int(e), int(x), int(y), o) for l, a, b, c, e, x, y, o in ports])
        sect = None
    elif re.match(r'SPECIALNETS \d+', s): sect = 'SN'; cur = None
    elif s == 'END SPECIALNETS': sect = None
    elif sect == 'PINS': buf += ' ' + s
    elif sect == 'SN':
        m = re.match(r'- (\S+)', s)
        if m: cur = m.group(1)
        for l, w, x1, y1, x2, y2 in re.findall(r'(met[45]) (\d+) \+ SHAPE STRIPE \( (-?\d+) (-?\d+) \) \( (-?\d+|\*) (-?\d+|\*) \)', s):
            x1 = int(x1); y1 = int(y1); x2 = x1 if x2 == '*' else int(x2); y2 = y1 if y2 == '*' else int(y2)
            if (x1, y1) != (x2, y2): straps.append((cur, l, int(w), x1, y1, x2, y2))
u = units
info = dict(units=u, die=die, pins=pins, straps=straps)
json.dump(info, open('core_info.json', 'w'))
W = (die[2] - die[0]) / u; H = (die[3] - die[1]) / u
sig = {k: v for k, v in pins.items() if v['use'] == 'SIGNAL'}
print('units', u, 'die', W, H, 'signal pins', len(sig), 'other pins', [k for k in pins if k not in sig], 'straps', len(straps))
from collections import Counter
print(Counter((v['ports'][0][0], v['ports'][0][7]) for v in sig.values()))
print(Counter((n, l, w) for n, l, w, *_ in straps))
L = ['VERSION 5.8 ;', 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', 'MACRO neat_decoder', '  CLASS BLOCK ;', '  ORIGIN 0 0 ;',
     f'  SIZE {W:.3f} BY {H:.3f} ;', '  SYMMETRY X Y R90 ;']
for k, v in sorted(sig.items()):
    L += [f'  PIN {k}', f'    DIRECTION {v["dir"]} ;', '    USE SIGNAL ;', '    PORT']
    for l, a, b, c, e, x, y, o in v['ports']:
        if o in ('N', 'S', 'FN', 'FS'): r = (x + a, y + b, x + c, y + e)
        else: r = (x + b, y + a, x + e, y + c)
        r = (min(r[0], r[2]), min(r[1], r[3]), max(r[0], r[2]), max(r[1], r[3]))
        L += [f'      LAYER {l} ;', '        RECT %.3f %.3f %.3f %.3f ;' % tuple(max(0, t) / u for t in r)]
    L += ['    END', f'  END {k}']
for net, use in (('VPWR', 'POWER'), ('VGND', 'GROUND')):
    L += [f'  PIN {net}', '    DIRECTION INOUT ;', f'    USE {use} ;', '    PORT']
    for n, l, w, x1, y1, x2, y2 in straps:
        if n != net: continue
        if y1 == y2: r = (x1, y1 - w // 2, x2, y1 + w // 2)
        else: r = (x1 - w // 2, y1, x1 + w // 2, y2)
        L += [f'      LAYER {l} ;', '        RECT %.3f %.3f %.3f %.3f ;' % tuple(t / u for t in r)]
    L += ['    END', f'  END {net}']
L += ['  OBS']
for l in ('li1', 'met1', 'met2', 'met3', 'met4', 'met5'):
    L += [f'    LAYER {l} ;', f'      RECT 0.000 0.000 {W:.3f} {H:.3f} ;']
L += ['  END', 'END neat_decoder', 'END LIBRARY']
open('neat_decoder.lef', 'w').write('\n'.join(L) + '\n')
