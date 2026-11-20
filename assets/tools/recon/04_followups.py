"""Step 4: small follow-ups.

- extract on_policy_algorithm.py (SB3) to confirm policy.zip contents
- copy manifest.json / image config json to the reference dir as evidence
- write a condensed layer inventory (course layers, minus vendored matplotlib deps)
  plus a deps package list
"""
import json
import os
import re
import tarfile

ARCHIVE = r"C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar"
BASE = r"C:/Users/25504/Documents/lite3-arena-lab/assets/reference/game2_image"
OUT = os.path.join(BASE, "vendor_notes")
LISTINGS = r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/out"


def dump(outer, rel, dst):
    data = outer.extractfile(outer.getmember(rel)).read()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(data)
    print("wrote", dst, len(data))


outer = tarfile.open(ARCHIVE, mode="r:")
manifest = json.load(outer.extractfile("manifest.json"))
dump(outer, "manifest.json", os.path.join(BASE, "docker_save_manifest.json"))
dump(outer, manifest[0]["Config"], os.path.join(BASE, "image_config.json"))

L06 = "2496c2680fae237323c92ef6dda34bd5f5160ce922a25243e3a0b240d034ec0c"
with outer.extractfile(outer.getmember(
        next(p for p in manifest[0]["Layers"] if p.startswith(L06)))) as f:
    tf = tarfile.open(fileobj=f, mode="r:")
    m = next(m for m in tf if m.name == "opt/game2/deps/stable_baselines3/common/on_policy_algorithm.py")
    data = tf.extractfile(m).read()
    dst = os.path.join(OUT, L06[:12], "opt/game2/deps/stable_baselines3/common/on_policy_algorithm.py")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "wb").write(data)
    print("extracted on_policy_algorithm.py", len(data))

# ---- condensed layer inventory from the full listings
labels = {
    "L06_2496c2680fae": "2496c2680fae...", "L07_c2fd827ce081": "c2fd827ce081...",
    "L08_262d2636e92d": "262d2636e92d...", "L09_ba665145dd3d": "ba665145dd3d...",
    "L10_6bfb0acee36d": "6bfb0acee36d...", "L11_70986ca2487e": "70986ca2487e...",
    "L12_f63d542a3751": "f63d542a3751...", "L13_53b3b7d5b04a": "53b3b7d5b04a...",
    "L14_f0484bda8bde": "f0484bda8bde...",
}
inv_dir = os.path.join(BASE, "layer_inventory")
os.makedirs(inv_dir, exist_ok=True)
deps_pkgs = set()
deps_total = 0
for fn in sorted(os.listdir(LISTINGS)):
    m = re.match(r"layer_(L\d+_.+)\.txt$", fn)
    if not m:
        continue
    label = m.group(1)
    rows = []
    for line in open(os.path.join(LISTINGS, fn), encoding="utf-8"):
        parts = line.lstrip().split(" ", 2)
        if len(parts) < 3:
            continue
        size, typ, name = parts[0], parts[1], parts[2].rstrip("\n")
        t = typ.strip("b'")
        if name.startswith("opt/game2/deps/"):
            deps_total += 1
            rel = name[len("opt/game2/deps/"):]
            if "/" not in rel:
                deps_pkgs.add(rel)
            continue
        rows.append((name, int(size), t))
    with open(os.path.join(inv_dir, f"{label}.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# layer {label} - members excluding opt/game2/deps/**\n")
        for name, size, t in rows:
            fh.write(f"{size:>10} {t} {name}\n")

with open(os.path.join(inv_dir, "deps_top_level.txt"), "w", encoding="utf-8") as fh:
    fh.write(f"# /opt/game2/deps: {deps_total} member entries; top-level entries:\n")
    for name in sorted(deps_pkgs):
        fh.write(name + "\n")
print("deps top-level entries:", len(deps_pkgs), "members:", deps_total)
