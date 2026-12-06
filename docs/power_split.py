#!/usr/bin/env python3
"""Split the measured power of the hybrid between the filter-bank part (u_fb), the spiking part (u_snn) and the rest.

Usage: power_split.py <challenge repository> <measure dir> [--json out.json]
<measure dir> is the output folder of the challenge's flow/measure.sh. Same inputs and the same root-clock correction
as flow/tools/power_by_class.py of the challenge, whose functions it uses.
A cell belongs to a part when its instance name carries the part's name, else when most of the named nets on its
pins do, else it takes the part of the nearest cell that has one (through nets with at most MAXFAN pins).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

MAXFAN = 64
PARTS = ("filter-bank part", "spiking part")


def part_of(text):
    """The routed netlist has legal names: u_fb.x became u_fb_x, and clock buffers carry the net's name inside."""
    fb, sn = "u_fb_" in text, "u_snn_" in text
    if fb != sn:
        return PARTS[0] if fb else PARTS[1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("challenge", type=Path, help="the challenge repository (for flow/tools)")
    ap.add_argument("measure_dir", type=Path)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.challenge, "flow", "tools"))
    from root_clock_correction import SUPPLY_PINS, read_netlist, read_report, root_network
    from power_by_class import cell_class, gated_trees
    duty = json.load(open(a.measure_dir / "power" / "power.json"))["clock_duty"]
    p_total = json.load(open(a.measure_dir / "power" / "power.json"))["p_total_uW"]
    cells = read_netlist(a.measure_dir / "gls" / "design.nl.v")
    root = root_network(cells, "clk")
    gated = gated_trees(cells, root)
    power = read_report(a.measure_dir / "power" / "sta" / "power_vcd_by_instance.rpt")
    clock_power = read_report(a.measure_dir / "power" / "sta_clock" / "power_vcd_by_instance.rpt")

    nets = defaultdict(list)
    for name, (_, pins) in cells.items():
        for pin, net in pins.items():
            if pin not in SUPPLY_PINS:
                nets[net].append(name)
    label, how = {}, Counter()
    for name, (_, pins) in cells.items():
        if name in root:
            label[name] = "root clock network"; how["root"] += 1
            continue
        if name.startswith(("FILLER", "TAP_", "PHY_")):
            label[name] = "fill and tap cells"; how["fill"] += 1
            continue
        p = part_of(name)
        if p:
            label[name] = p; how["name"] += 1
            continue
        votes = Counter(part_of(net) for pin, net in pins.items() if pin not in SUPPLY_PINS)
        votes.pop(None, None)
        if votes:
            label[name] = votes.most_common(1)[0][0]; how["net name"] += 1
    todo = deque(n for n in label if label[n] in (PARTS[0], PARTS[1]))
    while todo:
        name = todo.popleft()
        for pin, net in cells[name][1].items():
            if pin in SUPPLY_PINS or len(nets[net]) > MAXFAN:
                continue
            for other in nets[net]:
                if other not in label:
                    label[other] = label[name]; how["neighbour"] += 1
                    todo.append(other)
    tot = defaultdict(lambda: [0.0, 0.0, 0.0]); cnt = Counter()
    cls = defaultdict(lambda: defaultdict(float)); ccnt = defaultdict(Counter)
    for name, (internal, switching, leakage, _) in power.items():
        kind = root.get(name)
        if kind and name in clock_power:
            internal -= (1 - duty) * clock_power[name][0]
            if kind == "buffer":
                switching -= (1 - duty) * clock_power[name][1]
        part = label.get(name, "not assigned")
        cnt[part] += 1
        for i, v in enumerate((internal, switching, leakage)):
            tot[part][i] += v * 1e6
        c = cell_class(cells.get(name, ("?", {}))[0], name, root, gated)
        cls[part][c] += (internal + switching + leakage) * 1e6
        ccnt[part][c] += 1
    print("assigned by:", dict(how), " cells in netlist:", len(cells), " in report:", len(power))
    print(f"{'part':22s} {'cells':>8s} {'internal':>9s} {'switching':>10s} {'leakage':>8s} {'total µW':>9s}")
    s = 0.0
    for part, v in sorted(tot.items(), key=lambda kv: -sum(kv[1])):
        print(f"{part:22s} {cnt[part]:8d} {v[0]:9.3f} {v[1]:10.3f} {v[2]:8.3f} {sum(v):9.3f}")
        s += sum(v)
        for c, w in sorted(cls[part].items(), key=lambda kv: -kv[1]):
            print(f"    {c:28s} {ccnt[part][c]:8d} {w:9.3f}")
    print(f"sum {s:.3f} µW, power.json {p_total:.3f} µW")
    if a.json:
        json.dump({"p_total_uW": p_total, "sum_uW": s, "assigned_by": dict(how),
                   "parts": {p: {"cells": cnt[p], "internal_uW": v[0], "switching_uW": v[1], "leakage_uW": v[2],
                                 "total_uW": sum(v), "classes": dict(cls[p])} for p, v in tot.items()}},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
