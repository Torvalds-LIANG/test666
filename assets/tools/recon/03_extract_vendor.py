"""Step 3: extract a few extra small text files needed for evidence.

- usr/sbin/sshd wrapper from L12 (deployment path mentioned by readme)
- selected stable_baselines3 sources from L06 /opt/game2/deps (to document
  policy.zip layout and PPO defaults accurately); text only, ~150 KB total.
"""
import json
import os
import tarfile

ARCHIVE = r"C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar"
BASE = r"C:/Users/25504/Documents/lite3-arena-lab/assets/reference/game2_image"
OUT = os.path.join(BASE, "vendor_notes")
SB3 = "opt/game2/deps/stable_baselines3/"
WANT = {
    "f63d542a37510a1ac043827335db6f95310e3bc2152f756e6c9255ea953b0eb7": ["usr/sbin/sshd"],
    "2496c2680fae237323c92ef6dda34bd5f5160ce922a25243e3a0b240d034ec0c": [
        SB3 + "__init__.py",
        SB3 + "common/base_class.py",
        SB3 + "common/policies.py",
        SB3 + "common/save_util.py",
        SB3 + "common/type_aliases.py",
        SB3 + "ppo/ppo.py",
        SB3 + "common/vec_env/__init__.py",
    ],
}

outer = tarfile.open(ARCHIVE, mode="r:")
manifest = json.load(outer.extractfile("manifest.json"))
path_by_id = {p.split("/")[0]: p for p in manifest[0]["Layers"]}
os.makedirs(OUT, exist_ok=True)
for lid, names in WANT.items():
    with outer.extractfile(outer.getmember(path_by_id[lid])) as f:
        tf = tarfile.open(fileobj=f, mode="r:")
        found = {m.name: m for m in tf}
        for name in names:
            m = found.get(name)
            if m is None:
                print("missing:", name)
                continue
            data = tf.extractfile(m).read()
            dst = os.path.join(OUT, lid[:12], *name.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(data)
            print(f"extracted {name} {len(data)}B")
