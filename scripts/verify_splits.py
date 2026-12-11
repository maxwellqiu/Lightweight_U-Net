"""Verify the patient-level split used in the paper.

    python scripts/verify_splits.py [splits_dir]

Checks that no patient (BUS-BRA `Case`) and no image appears in more than one
of train/val/test, and prints patient and image counts with the benign /
malignant distribution of each partition. Split: utils/splits.py, seed 42,
grouped by `case`, stratified by the patient's pathology.
"""
import itertools
import os
import sys

import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "splits"
parts = {n: pd.read_csv(os.path.join(d, f"{n}.csv"), dtype={"case": str})
         for n in ("train", "val", "test")}

ok = True
print("== Overlap ==")
for a, b in itertools.combinations(parts, 2):
    pat = set(parts[a].case) & set(parts[b].case)
    img = set(parts[a].image_path) & set(parts[b].image_path)
    ok &= not pat and not img
    print(f"{a:5s}-{b:5s}  shared patients: {len(pat)}  shared images: {len(img)}")

mixed = pd.concat(parts.values()).groupby("case").label.nunique().gt(1).sum()
print(f"\nPatients with mixed pathology: {mixed}")

print("\n== Counts ==")
print(f"{'split':6s} {'patients':>8s} {'images':>7s} {'img benign':>11s} {'img malig':>10s} "
      f"{'pat benign':>11s} {'pat malig':>10s}")
tot = pd.concat(parts.values())
for n, p in [*parts.items(), ("total", tot)]:
    pl = p.groupby("case").label.first()
    print(f"{n:6s} {p.case.nunique():8d} {len(p):7d} {(p.label == 'benign').sum():11d} "
          f"{(p.label == 'malignant').sum():10d} {(pl == 'benign').sum():11d} "
          f"{(pl == 'malignant').sum():10d}")
per_pat = tot.groupby("case").size().value_counts().sort_index()
print("\nImages per patient:", per_pat.to_dict())
print("\nRESULT:", "PASS (zero overlap)" if ok else "FAIL")
sys.exit(0 if ok else 1)
