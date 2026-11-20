import pathlib
p = pathlib.Path(r"C:/Users/25504/Documents/lite3-arena-lab/assets/tools/recon/04_followups.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
    "        size, typ, name = parts\n",
    "        size, typ, name = parts[0], parts[1], parts[2].rstrip(\"\\n\")\n",
)
p.write_text(s, encoding="utf-8")
print("patched")
