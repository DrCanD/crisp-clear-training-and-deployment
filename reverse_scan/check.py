"""Verify saved single-scan measurements without starting a training job."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

if not __debug__:
    raise RuntimeError("Use ordinary Python without -O")
where = Path(__file__).resolve().parent
data = where / "SourceData"
proof = where / "Proof"
seeds = set(range(51001, 51006))
targets = {"shd": 85, "ssc": 50, "dvs": 60}
labels = {"SHD": "shd", "SSC": "ssc", "DVS Gesture": "dvs"}


def rows(name):
    with (data / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10), (a, b)


def keyed(records, *fields):
    out = defaultdict(list)
    for row in records:
        out[tuple(row[f] for f in fields)].append(row)
    return out


def med(records, name):
    return median(float(e[name]) for e in records)


def gain(a, b):
    return 100.0 * (1.0 - float(a) / float(b))


def verify_sources():
    from check_extensions import inventory
    inventory()
    log = read(proof / "check.json")
    assert log["sha256"] == digest(proof / "SingleScan.lean")
    assert log["exit_status"] == 0 and len(log["theorems"]) == 8
    assert all(set(v) <= set(log["permitted_axioms"]) for v in log["theorems"].values())
    print("Source digests and archived Lean record verified (8 theorems).")


def gradients():
    names = "bits stress T seed full blocked cut fd dx dr dm dh".split()
    raw = [dict(zip(names, r.values(), strict=True)) for r in rows("boundary_gradients")]
    assert len(raw)==96
    for bits, limit in [("64", 1e-9), ("32", 1e-4)]:
        q = [x for x in raw if x["bits"] == bits]
        assert len(q) == 48 and max(int(x["T"]) for x in q) == 65536
        peak = max(max(float(r[k]) for r in q) for k in ("blocked", "full"))
        assert peak < limit
        print(f"CPU FP{bits} maximum joint gradient error {peak:.6g}, "
              f"median cut error {med(q,'cut'):.6g}.")
    fd = [float(x["fd"]) for x in raw if x["fd"]]
    assert len(fd) == 6 and max(fd) < 1.73e-10
    for f, n, columns in [
        ("operator_checks", 6, ["rel"]), ("network_checks", 6, ["rel"]),
        ("tpu_operators", 9, ["rel"]), ("tpu_checks", 15, ["beta1", "beta5"])
    ]:
        q = [r for r in rows(f) if r["method"] == "one"]
        assert len(q) == n
        peak = max(float(r[k]) for k in columns for r in q)
        assert peak < 1e-4
        print(f"{f}, one scan, n={n}, max relative gradient error {peak:.6g}.")
    print("Separate TPU Adam step relative error, maximum",
          max(float(r["step_rel"]) for r in q))


def timing():
    results = {}
    specs = [
        ("RTX 4070", "epochs", "accuracy", "train_s", 90),
        ("TPU", "tpu_epochs", "val_pct", "cum_s", 60),
        ("L4", "l4_epochs", "val_pct", "wall_s", 70)
    ]
    for platform, file, acc, clock, nruns in specs:
        blocks = keyed(rows(file), "task", "seed", "method")
        assert len(blocks) == nruns
        for (task, seed, method), a in blocks.items():
            a.sort(key=lambda r: int(r["epoch"]))
            assert [int(r["epoch"]) for r in a] == list(range(1, 37 if task == "dvs" else 25))
            assert all(float(r[clock]) > float(p[clock]) for p, r in zip(a, a[1:]))
            if platform != "L4":
                for r in a:
                    same(r[acc], 100 * int(r["correct"]) / int(r.get("n", r.get("nvalid"))))
            cuts = [targets[task]]
            if platform == "L4":
                cuts.append({"shd": 90, "ssc": 70}[task])
            for cut in cuts:
                run = 0
                for r in a:
                    run = run + 1 if float(r[acc]) >= cut else 0
                    if run == 3:
                        break
                assert run == 3, (task, seed, method, cut)
                results[platform, task, seed, method, cut] = (
                    int(r["epoch"]), float(r[clock]), float(a[-1][acc]))
    for platform, file, clock in [("RTX 4070", "main_runs", "hit_gpu_s"),
                                   ("TPU", "tpu_fits", "hit_s"), ("L4", "l4_targets", "wall_s")]:
        for r in rows(file):
            ds = r["task"].lower()
            cut = int(r.get("target_pct", targets[ds]))
            epoch, time, last = results[platform, ds, r["seed"], r["method"], cut]
            same(r[clock], time)
            if platform == "L4":
                same(epoch, r["confirmation_epoch"])
            else:
                same(last, r["final_pct"])
    for r in rows("TPU_paired_times"):
        for m in ("ad", "remat", "one", "two"):
            ds = r["task"]
            ep, tm, _ = results["TPU", ds, r["seed"], m, targets[ds]]
            same(r["confirmation_epoch"], ep)
            same(r[m + "_seconds"], tm)
    pairs = rows("training_times")
    assert len(pairs) == 40
    summary = []
    for (platform, task), q in sorted(keyed(pairs, "device", "task").items()):
        assert {int(r["seed"]) for r in q} == seeds and len(q) == 5
        ds = labels[task]
        for r in q:
            assert r["clock"] == ("wall" if platform == "L4" else "update")
            assert int(r["target_pct"]) == targets[ds]
            for col, method in [("stored_or_ad_s", "ad" if platform == "TPU" else "bptt"),
                                ("recomputed_s", "remat"), ("two_s", "two"), ("one_s", "one")]:
                same(r[col], results[platform, ds, r["seed"], method, targets[ds]][1])
            same(r["saving_pct"], gain(r["one_s"], r["recomputed_s"]))
        vs_two = median(gain(x["one_s"], x["two_s"]) for x in q)
        vs_remat = med(q, "saving_pct")
        summary.append((platform, task, vs_remat, vs_two))
        print(f"{platform:8} {task:11} vs recomputation {vs_remat:+.3f}%   vs two {vs_two:+.3f}%")
    assert len(summary) == 8
    for r in rows("target_summary"):
        q = [a for a in pairs if a["device"] == r["device"] and a["task"] == r["task"]]
        for col in ["stored_or_ad_s", "recomputed_s", "two_s", "one_s"]:
            same(r["median_" + col], med(q, col))
        for ref in ("stored_or_ad", "recomputed", "two"):
            scores = [gain(a["one_s"], a[ref + "_s"]) for a in q]
            same(r["median_saving_vs_" + ref + "_pct"], median(scores))
            same(r["wins_vs_" + ref], sum(x > 0 for x in scores))
    for r in rows("l4_summary"):
        keys = [("L4", r["task"].lower(), str(s), r["method"], int(r["target_pct"])) for s in seeds]
        same(r["median_epoch"], median(results[k][0] for k in keys))
        same(r["median_wall_s"], median(results[k][1] for k in keys))
        same(r["mean_final_validation_pct"], mean(results[k][2] for k in keys))
    print("220 training trajectories, 40 four-way timing pairs and all 140 L4 targets verified.")


def memory():
    groups = keyed(rows("block_times"), "task", "C", "method")
    grid = rows("block_grid")
    assert len(groups) == len(grid) == 84
    for r in grid:
        q = groups[r["task"], r["C"], r["method"]]
        assert len(q) == 17
        for stage, count in [("cal", 5), ("eval", 9)]:
            sub = [x for x in q if x["stage"] == stage]
            assert len(sub) == count
            same(r[stage + "_ms"], med(sub, "ms"))
        same(r["peak_MiB"], max(float(r[col]) for col in ["eager_peak_MiB", "graph_peak_MiB"]))
    choices = {}
    for r in rows("memory_caps"):
        methods = ["bptt", "remat"] if r["arm"] == "fast_bptt" else [r["arm"]]
        eligible = [a for a in grid if a["task"] == r["task"] and a["method"] in methods
                    and float(a["peak_MiB"]) <= float(r["cap_MiB"])]
        assert len(eligible) == int(r["feasible"])
        if not eligible:
            assert r["C"] == r["eval_ms"] == ""
            continue
        pick = min(eligible, key=lambda a: float(a["cal_ms"]))
        assert pick["C"] == r["C"] and pick["method"] == r["implementation"]
        same(pick["eval_ms"], r["eval_ms"])
        choices[r["task"], r["cap_MiB"], r["arm"]] = pick
    for r in rows("budget_pairs"):
        a, b = (choices[r["task"], r["cap_MiB"], k] for k in ("one", r["reference"]))
        same(r["one_gain_pct"], gain(a["eval_ms"], b["eval_ms"]))
    for r in rows("gpu_update_memory"):
        q = [x for x in rows("main_runs") if x["task"] == labels[r["task"]] and x["method"] == r["method"]]
        same(r["additional_peak_MiB"], med(q, "extra_MiB"))
    order = keyed(rows("order_check"), "task", "group", "arm")
    for r in rows("order_summary"):
        def value(i, arm):
            return mean(float(x["ms"]) for x in order[r["task"], str(i), arm])
        values = [gain(value(i, "one"), value(i, r["reference"])) for i in range(12)]
        same(median(values), r["median_gain"])
        assert sum(v > 0 for v in values) == int(r["wins"])
    print("Memory and timing checked at 84 grid points, including cap selection and order controls.")


def quality():
    q = keyed(rows("official_runs"), "task", "method")
    assert len(q) == 18
    for r in rows("official_summary"):
        a = q[r["task"], r["method"]]
        assert len(a) == 5 and {int(x["seed"]) for x in a} == seeds
        for x in a:
            same(100 * int(x["correct"]) / int(x["n"]), x["accuracy"])
        for prefix in ("", "strict_"):
            acc = [float(x[prefix + "accuracy"]) for x in a]
            same(mean(acc), r[prefix + "mean"])
            same(stdev(acc), r[prefix + "sd"])
        if r["method"] == "one":
            print(f"{r['task']} test accuracy {float(r['mean']):.4f}%   disjoint {float(r['strict_mean']):.4f}%")
    for r in rows("official_paired"):
        def scores(m):
            return {x["seed"]: float(x["accuracy"]) for x in q[r["task"], m]}
        a, b = scores("one"), scores(r["reference"])
        same(mean(a[s] - b[s] for s in a), r["delta_pp"])
        same(sum(int(x["mismatches_to_one"]) for x in q[r["task"], r["reference"]]), r["disagreements"])
    long = keyed(rows("long_runs"), "task", "T", "method")
    for r in rows("long_summary"):
        a = long[r["task"], r["T"], r["method"]]
        assert len(a) == 5
        same(mean(float(x["final_pct"]) for x in a), r["final_mean"])
        same(med(a, "extra_MiB"), r["extra_median_MiB"])
        same(med(a, "update_ms"), r["update_median_ms"])
    for name, cols, field in [("movement", ["bins","method"], "accuracy")]:
        groups = keyed(rows(name + "_runs"), *cols)
        for r in rows(name + "_summary"):
            a = groups[tuple(r[k] for k in cols)]
            same(mean(float(x[field]) for x in a), r["mean"])
            for x in a:
                same(x[field], 100 * int(x["correct"]) / int(x["n"]))
    print("Official tests, long sequence timings and movement rows verified.")


def speaker_check():
    groups = rows("ssc_cluster_counts")
    assert len(groups) == 498 and sum(int(x["n"]) for x in groups) == 20382
    for r in rows("official_summary"):
        if r["task"] == "ssc":
            same(r["mean"], 100 * sum(int(x[r["method"]]) for x in groups) / 101910)
    try:
        import numpy as np
    except ImportError:
        print("NumPy is required for the complete audit.")
        return
    n = np.array([int(x["n"]) for x in groups])
    for r in rows("official_paired"):
        if r["task"] != "ssc":
            continue
        rng = np.random.default_rng(52012)
        delta = np.array([(int(x["one"]) - int(x[r["reference"]])) / 5 for x in groups])
        values = []
        for _ in range(100):
            ids = rng.integers(498, size=(100, 498))
            values.extend(100 * delta[ids].sum(1) / n[ids].sum(1))
        lo, hi = np.percentile(values, [2.5, 97.5])
        same(lo, r["ssc_speaker_p025"])
        same(hi, r["ssc_speaker_p975"])
    print("All five SSC speaker intervals verified, 10,000 paired bootstrap draws per reference.")


if __name__ == "__main__":
    verify_sources()
    gradients()
    timing()
    memory()
    quality()
    speaker_check()
    from A100.verify_tables import validate
    validate()
    from A100.verify_extra import validate as check_more
    check_more()
    print("PASS")
