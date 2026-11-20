#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract text from PPTX (Office Open XML) via zipfile: slides in order, one line per a:t."""
import os, re, sys, zipfile, html
from pathlib import Path

ROOT = Path(r"C:/Users/25504/Desktop/Lite3/01_Teaching Materials ｜ 教学课件")
OUT = Path(r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/out")
OUT.mkdir(parents=True, exist_ok=True)

def slide_key(name):
    m = re.search(r"slides/slide(\d+)\.xml$", name)
    return int(m.group(1)) if m else 10**9

for dirpath, dirs, files in os.walk(ROOT):
    for fn in files:
        if not fn.lower().endswith(".pptx"):
            continue
        p = Path(dirpath) / fn
        try:
            z = zipfile.ZipFile(p)
        except Exception as e:
            print(f"[ERR] {p}: {e}"); continue
        names = sorted([n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)], key=slide_key)
        lines = []
        for n in names:
            xml = z.read(n).decode("utf-8", "ignore")
            texts = re.findall(r"<a:t>(.*?)</a:t>", xml, flags=re.S)
            texts = [html.unescape(t) for t in texts if t.strip()]
            lines.append(f"\n===== {n} =====")
            lines.extend(texts)
        safe = re.sub(r"[^\w\-.]+", "_", fn)[:80]
        outp = OUT / f"pptx_{safe}.txt"
        outp.write_text("\n".join(lines), encoding="utf-8")
        print(f"[OK] {fn}  slides={len(names)}  chars={sum(len(x) for x in lines)} -> {outp.name}")
