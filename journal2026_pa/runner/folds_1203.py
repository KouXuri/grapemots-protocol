#!/usr/bin/env python3
"""The folds of the cross-validated detectors, read from their split files on raptor (2026-12-03).

crop detectors (YOLO26s and YOLO26m): datasets/rev_lovo_0920/index.json (one entry per test video and seed)
whole-frame detectors: datasets/grapemots_fullframe_pponly_0922/<test video>/images/{train,val} (file name prefixes)
Writes cadence_journal_1119/results/folds_1203.json: per representation, test video and seed, the training and the
selection videos, and the training frames or tiles per video. Archived as a frozen result; Fig. 2b and the claims read it.
    .venv/bin/python cadence_journal_1119/tools/folds_1203.py      (on raptor)
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/kou/my_env/yolo26")
out = {"crop": [], "whole": []}
for r in json.loads((ROOT / "datasets/rev_lovo_0920/index.json").read_text()):
    if not r["run"].startswith("PathPlanning"):
        continue
    out["crop"].append(dict(test=r["test"], seed=r["seed"], train=r["train"], selection=r["val"],
                            train_tiles=r["train_tiles"], selection_tiles=r["val_tiles"]))
for t in [f"PathPlanning_{i}" for i in range(2, 9)]:
    d = ROOT / "datasets/grapemots_fullframe_pponly_0922" / t / "images"
    tr = Counter(p.name.split("__")[0] for p in (d / "train").iterdir())
    va = Counter(p.name.split("__")[0] for p in (d / "val").iterdir())
    out["whole"].append(dict(test=t, train=sorted(tr), selection=sorted(va), train_frames=dict(sorted(tr.items())),
                             selection_frames=dict(sorted(va.items()))))
dest = ROOT / "cadence_journal_1119/results/folds_1203.json"
dest.write_text(json.dumps(out, indent=1) + "\n")
print(len(out["crop"]), len(out["whole"]))
