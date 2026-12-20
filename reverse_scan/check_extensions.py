"""Offline validation of the additional proofs, saved gradients and stream tests."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without optimization to enable all checks.")

def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()

def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def inventory():
    expected = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    names = set()
    for line in expected:
        value, name = line.split("  ", 1)
        assert name not in names and digest(name) == value, name
        names.add(name)
    files = table("SOURCE_MAP.csv")
    assert len(files) == len(names)-1
    assert {r["member"] for r in files} == names-{"SOURCE_MAP.csv"}
    for r in files:
        assert r["distributed_sha256"] == digest(r["member"]), r["member"]
        assert re.fullmatch("[0-9a-f]{64}", r["source_sha256"]), r["member"]
    print("Verified", len(names), "file hashes and",len(files),"provenance rows.",flush=True)

def lean_record():
    report = json.loads((ROOT / "D44/check.json").read_bytes())
    assert report["lean"] == "4.19.0" and report["warnings_as_errors"] is True
    expected = []
    for stem in ("VariableScan", "ScheduleReal"):
        file = f"D44/{stem}.lean"
        assert digest(file) == report["sha256"][f"{stem}.lean"]
        code = (ROOT / file).read_text(encoding="utf-8")
        expected.extend(re.findall(r"^#print axioms ([\w.]+)$", code, re.M))
    assert re.fullmatch("[0-9a-f]{64}", report["sha256"]["mathlib lake-manifest.json"])
    assert len(set(expected)) == 15 and list(report["theorems"]) == expected
    for axioms in report["theorems"].values():
        assert set(axioms) <= {"Classical.choice", "propext", "Quot.sound"}
    print("D44 verified both Lean source digests and 15 archived axiom reports.", flush=True)


def optimal_workspace():
    pairs = table("D45/irregular/paired.csv")
    one = {(r["clock"],int(r["T"])):int(r["workspace"]) for r in pairs if r["schedule"]=="one_reverse"}
    opts = table("D45/optimum/optimal.csv")
    assert len(opts)==6 and set(one)==set(itertools.product(("unit","irregular"),(100,1600,25600)))
    assert set(one)=={(r["clock"],int(r["T"])) for r in opts}
    for row in opts:
        n, step = int(row["T"]), int(row["C"])
        minimum = min(1024*c + 4096*((n-1)//c) for c in range(1,n+1))
        assert minimum == 1024*int(row["extra_kib"])
        assert int(row["enumerated"]) == n and int(row["history"]) == 1024*step
        assert int(row["checkpoints"]) == 4096*((n-1)//step)
        assert int(row["history"]) + int(row["checkpoints"]) == minimum
        assert int(row["one_reverse"]) == one[row["clock"],n]
        assert int(row["workspace"]) == int(row["one_reverse"]) + minimum
        assert int(row["dx_lag"])==0 and 0 <= float(row["joint_rel"]) < 1.e-10
    print("D45 verified the six integer block minima and numerical records.",flush=True)

if __name__=="__main__":
    inventory()
    lean_record()
    for path in ("D43/check.py","D45/check.py"):
        subprocess.run([sys.executable,"-B",str(ROOT/path)],cwd=ROOT,check=True)
    optimal_workspace()
    print("PASS")
