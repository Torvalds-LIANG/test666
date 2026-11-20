"""Step 2: selectively extract small text/code files from the 9 course layers.

Never extracts the 8GB conda layer nor large binaries (opencode, .so, .pyc).
Writes:
  assets/reference/game2_image/by_layer/Lxx_<id>/<path>   (raw file per layer, for history)
  assets/reference/game2_image/final_rootfs/<path>        (last-writer-wins snapshot)
  assets/reference/game2_image/INVENTORY.tsv
"""
import json
import os
import posixpath
import re
import tarfile

ARCHIVE = r"C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar"
BASE = r"C:/Users/25504/Documents/lite3-arena-lab/assets/reference/game2_image"
BY_LAYER = os.path.join(BASE, "by_layer")
FINAL = os.path.join(BASE, "final_rootfs")
LAYERS = [
    ("L06", "2496c2680fae237323c92ef6dda34bd5f5160ce922a25243e3a0b240d034ec0c"),
    ("L07", "c2fd827ce081dcc69bfe7b1d87c437671545b3a4051b7eec0ed619bbb7f4b1fc"),
    ("L08", "262d2636e92d9c2116399473382b74a822436b94e24f2211a846c72661bc51ac"),
    ("L09", "ba665145dd3d0c6acf4dcf69927de3b92a01f65f2e0fa04920c35f6992d2a942"),
    ("L10", "6bfb0acee36d01f8b1d306acb92f5f26bd6297a5c7e23e07c8f06da12690643a"),
    ("L11", "70986ca2487ee21a274cfa2aa709ad215dc71b5c15b7d55f57951d2f845486b2"),
    ("L12", "f63d542a37510a1ac043827335db6f95310e3bc2152f756e6c9255ea953b0eb7"),
    ("L13", "53b3b7d5b04a1e50d2388c5877d87033530e298598b6dd3413d482fccc0b4c24"),
    ("L14", "f0484bda8bdedf9ca3efae8c7b8ffc1d7a302890ffdabfc8ef8cbb81f0333ece"),
]
MAX_SIZE = 2 * 1024 * 1024
SKIP_EXT = (".so", ".pyc", ".a", ".o", ".distrib", ".gz", ".bin", ".whl", ".pt", ".pth", ".zip",
            ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".otf")
KEEP_PREFIX = (
    "opt/game2/", "opt/game2-harness/", "usr/local/bin/game2", "usr/local/bin/game2-",
    "etc/opencode/", "workspace/", "root/", "etc/ssh/", "etc/passwd", "etc/group",
    "etc/hostname", "etc/hosts", "etc/environment", "etc/profile.d/",
)
TEXT_EXT = (".py", ".md", ".txt", ".json", ".jsonc", ".sh", ".bash", ".yaml", ".yml",
            ".toml", ".cfg", ".ini", ".conf", ".css", ".html", ".js", ".ts", ".xml", ".service")
KEYWORDS = ("lite3", "arena", "game2", "opponent", "collision", "out_of_bound", "out-of-bound",
            "rules", "task", "policy", "ppo", "reward", "observation", "gym", "env")


EXPLICIT = {
    "usr/local/bin/game2", "usr/local/bin/game2-entrypoint", "usr/local/bin/game2-env-check",
    "etc/ssh/sshd_config", "etc/passwd", "etc/group", "etc/hostname", "etc/hosts",
    "usr/sbin/sshd",
}


def keep(name: str) -> bool:
    if name.endswith("/"):
        return False
    base = posixpath.basename(name)
    if base.endswith(SKIP_EXT):
        return False
    if name.startswith("opt/game2/deps/"):
        return False
    if name in EXPLICIT:
        return True
    if not any(name.startswith(p) for p in KEEP_PREFIX):
        return False
    return base.endswith(TEXT_EXT) or "/" not in name


def main():
    os.makedirs(BY_LAYER, exist_ok=True)
    os.makedirs(FINAL, exist_ok=True)
    outer = tarfile.open(ARCHIVE, mode="r:")
    manifest = json.load(outer.extractfile("manifest.json"))
    path_by_id = {p.split("/")[0]: p for p in manifest[0]["Layers"]}
    rows = []
    for label, lid in LAYERS:
        rel = path_by_id[lid]
        layer_dir = os.path.join(BY_LAYER, f"{label}_{lid[:12]}")
        with outer.extractfile(outer.getmember(rel)) as f:
            tf = tarfile.open(fileobj=f, mode="r:")
            for m in tf:
                if not m.isfile() or m.size > MAX_SIZE or not keep(m.name):
                    continue
                data = tf.extractfile(m).read()
                safe = m.name.replace("\\", "/")
                dst = os.path.join(layer_dir, *safe.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as fh:
                    fh.write(data)
                dst2 = os.path.join(FINAL, *safe.split("/"))
                os.makedirs(os.path.dirname(dst2), exist_ok=True)
                with open(dst2, "wb") as fh:
                    fh.write(data)
                rows.append((label, m.name, m.size, dst))
    with open(os.path.join(BASE, "INVENTORY.tsv"), "w", encoding="utf-8", newline="") as fh:
        fh.write("layer\tpath\tsize\tstored_at\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    print(f"extracted {len(rows)} files into {BY_LAYER} and {FINAL}")


if __name__ == "__main__":
    main()
