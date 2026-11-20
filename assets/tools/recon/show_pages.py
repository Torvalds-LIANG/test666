#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Print selected pages from dumped PDF text:  python show_pages.py <tag> <p1,p2,...>"""
import sys, os, re
OUT = r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/out"
tag = sys.argv[1]
pages = [int(x) for x in sys.argv[2].split(",")]
txt = open(os.path.join(OUT, tag + ".txt"), encoding="utf-8").read()
parts = re.split(r"\n\n########## PAGE (\d+) ##########\n", txt)
# parts: ['', '1', text1, '2', text2, ...]
d = {int(parts[i]): parts[i+1] for i in range(1, len(parts), 2)}
for p in pages:
    print(f"\n================ {tag} PAGE {p} ================")
    print(d.get(p, "<no page>"))
