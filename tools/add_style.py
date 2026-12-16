"""Put a trained snapshot in the page's walking-style menu.

    train/.venv/bin/python tools/add_style.py NAME ORDER "Title" "Note" snapshot.pkl config.json [vx=.08 back=-.06 wz=.6] [heading=1]

heading: he holds his direction by himself with this gain, and a short key press is walked out to two steps."""
import json, re, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
name, order, title, note, pkl, cfg = sys.argv[1:7]; kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[7:])}
d = ROOT / "policies" / name; d.mkdir(exist_ok=True)
shutil.copy(pkl, d / "params.pkl"); (d / "config.json").write_text(re.sub(r"/home/[^/\"]+/biped/", "", Path(cfg).read_text()))          # no machine paths
head = kw.pop("heading", 0)
subprocess.run([sys.executable, ROOT / "tools/export_policy.py", d / "params.pkl", d / "config.json", d / "policy.npz", *([str(head)] if head else [])], check=True)
(d / "info.json").write_text(json.dumps(dict(title=title, note=note, order=int(order), **{"vx": .08, "back": -.06, "wz": .6, **kw}), indent=1))
