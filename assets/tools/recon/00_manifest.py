"""Step 0: read docker-save manifest from the 8GB image archive.

Opens the outer tar in random-access mode ('r:') and prints:
  - top-level members
  - manifest.json / repositories
  - per-layer sizes and the ordering (base vs course-added)
No layer.tar is fully read here.
"""
import json
import sys
import tarfile
import time

ARCHIVE = r"C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar"

t0 = time.time()
outer = tarfile.open(ARCHIVE, mode="r:")
members = outer.getmembers()
print(f"[outer] {len(members)} members, open+scan in {time.time()-t0:.1f}s")
for m in members:
    if m.isfile() or m.isdir():
        print(f"  {m.size:>13,}  {m.name}")

# manifest.json
mf = outer.extractfile("manifest.json")
manifest = json.load(mf)
print("\n[manifest.json]")
print(json.dumps(manifest, indent=2)[:4000])

for name in ("repositories",):
    try:
        f = outer.extractfile(name)
        print(f"\n[{name}]")
        print(f.read().decode("utf-8", "replace")[:2000])
    except KeyError:
        print(f"\n[{name}] absent")

# config file next to manifest
cfgname = manifest[0]["Config"] if manifest else None
if cfgname:
    f = outer.extractfile(cfgname)
    cfg = json.load(f)
    print(f"\n[{cfgname}] keys: {sorted(cfg.keys())}")
    print(json.dumps(cfg, indent=2)[:8000])
