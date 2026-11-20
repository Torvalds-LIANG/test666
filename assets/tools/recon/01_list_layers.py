"""Step 1: list members of every layer.tar without decompressing/extracting.

Outer docker-save tar is opened in random-access mode; each layer.tar is exposed
as a seekable sub-file (tarfile._FileInFile), so listing a layer reads only tar
headers. Full listings are written for the 9 course layers; base layers and the
/opt/conda layer get summaries only.
"""
import collections
import json
import os
import re
import tarfile
import time

ARCHIVE = r"C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar"
OUT = r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/out"
COURSE_LAYERS = {  # layer id -> short label, from history analysis
    "2496c2680fae237323c92ef6dda34bd5f5160ce922a25243e3a0b240d034ec0c": "L06",
    "c2fd827ce081dcc69bfe7b1d87c437671545b3a4051b7eec0ed619bbb7f4b1fc": "L07",
    "262d2636e92d9c2116399473382b74a822436b94e24f2211a846c72661bc51ac": "L08",
    "ba665145dd3d0c6acf4dcf69927de3b92a01f65f2e0fa04920c35f6992d2a942": "L09",
    "6bfb0acee36d01f8b1d306acb92f5f26bd6297a5c7e23e07c8f06da12690643a": "L10",
    "70986ca2487ee21a274cfa2aa709ad215dc71b5c15b7d55f57951d2f845486b2": "L11",
    "f63d542a37510a1ac043827335db6f95310e3bc2152f756e6c9255ea953b0eb7": "L12",
    "53b3b7d5b04a1e50d2388c5877d87033530e298598b6dd3413d482fccc0b4c24": "L13",
    "f0484bda8bdedf9ca3efae8c7b8ffc1d7a302890ffdabfc8ef8cbb81f0333ece": "L14",
}
INTEREST = [
    "opt/game2", "opt/game2-harness", "usr/local/bin/game2", "usr/local/bin",
    "workspace", "root", "opt/conda", "etc", "usr/share", "home",
    "README", "readme", "policy", "rules", "task", "arena", "game2",
]
os.makedirs(OUT, exist_ok=True)

outer = tarfile.open(ARCHIVE, mode="r:")
manifest = json.load(outer.extractfile("manifest.json"))
layer_paths = manifest[0]["Layers"]
id2path = {p.split("/")[0]: p for p in layer_paths}
print(f"{len(layer_paths)} layers in manifest")

summary = []
for i, rel in enumerate(layer_paths, 1):
    lid = rel.split("/")[0]
    outer_m = outer.getmember(rel)
    label = COURSE_LAYERS.get(lid)
    t0 = time.time()
    names = []
    kinds = collections.Counter()
    total_uncompressed = 0
    with outer.extractfile(outer_m) as f:
        try:
            tf = tarfile.open(fileobj=f, mode="r:")
            for m in tf:
                names.append((m.name, m.size, m.type))
                kinds[m.type] += 1
                if m.isfile():
                    total_uncompressed += m.size
            tf.close()
        except Exception as e:  # pragma: no cover - diagnostic
            print(f"  !! layer {i} {lid[:12]} list error: {e!r}")
    dt = time.time() - t0
    print(f"layer{i:02d} {lid[:12]} size={outer_m.size:>13,} members={len(names):>7,} "
          f"files_sum={total_uncompressed:>13,} {dt:5.1f}s {label or ''}")
    top = collections.Counter(n.split("/")[0] for n, _, _ in names)
    print("        top:", dict(top.most_common(12)))
    summary.append({
        "index": i, "layer_id": lid, "label": label,
        "compressed": outer_m.size, "uncompressed_files_sum": total_uncompressed,
        "members": len(names), "types": dict(kinds),
    })
    if label:
        with open(os.path.join(OUT, f"layer_{label}_{lid[:12]}.txt"), "w", encoding="utf-8") as fh:
            for n, s, t in names:
                fh.write(f"{s:>12} {t} {n}\n")
    else:
        # only record top-level directories for base layers
        with open(os.path.join(OUT, f"layer_{i:02d}_{lid[:12]}_toplevel.txt"), "w", encoding="utf-8") as fh:
            for n, s, t in names:
                if "/" not in n.rstrip("/"):
                    fh.write(f"{s:>12} {t} {n}\n")

# cross-layer interest hits
print("\n=== interest scan across layer listings ===")
for fn in sorted(os.listdir(OUT)):
    if not fn.startswith("layer_"):
        continue
    path = os.path.join(OUT, fn)
    hits = [ln.rstrip("\n") for ln in open(path, encoding="utf-8")
            if any(k in ln for k in ("opt/game2", "usr/local/bin/game2", "workspace/", "game2"))]
    print(f"\n-- {fn}: {len(hits)} hits")
    for h in hits[:60]:
        print("   ", h)
    if len(hits) > 60:
        print(f"    ... {len(hits)-60} more")

with open(os.path.join(OUT, "layer_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
print("\nwrote", os.path.join(OUT, "layer_summary.json"))
