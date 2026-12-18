"""Shared frozen code paths and serialisation, SI throughout."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'source/FR5_Aero/rl'
sys.path[:0] = [str(SRC), str(SRC.parent)]
from foundation import Material
from foundation_world import ConvexPadContact, _frame
from surface_foundation import FastFoundation
DT = 1/1920
def save_csv(file, rows):
    with open(HERE/file, 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def report(file, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    print(text, flush=True)
    (HERE/file).write_text(text+'\n')
def sha(x):
    return hashlib.sha256(x).hexdigest()
def maxabs(v):
    return float(np.max(np.abs(v)))
