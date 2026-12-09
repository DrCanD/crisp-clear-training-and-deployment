"""Recompute sampling-site comparisons from aggregate records. No model fitting."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
TASKS = ("emg", "mhealth", "audio")
TRIPLE = ["mean_pp", "lo_pp", "hi_pp"]


def table(name, folder=TABLES):
    return pd.read_csv(folder / f"{name}.csv")


def compare(actual, expected, tol=1e-9):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def historical():
    sites = table("historical_sites")
    compare(100 * (sites.sampled_correct - sites.baseline_correct) / sites.inputs,
            sites.signed_gap_pp)
    by_seed = sites.pivot(index=["dataset", "seed"], columns="site", values="signed_gap_pp")
    fig = table("F1_historical", FIGURES).replace({"dataset": {1: "shd", 2: "ssc"}})
    compare(by_seed.loc[:, ["pa_in", "pa_mid", "pa_both"]].sort_index().values,
            fig.set_index(["dataset", "seed"]).sort_index().values)
    print("1. Mean sampling costs in points")
    print((-by_seed.groupby(level=0).mean()).round(4).to_string())


def intervention():
    fits = table("intervention")
    compare(fits.D, fits.early_acc - fits.late_acc)
    arms = {k: f.set_index(["task", "seed"], verify_integrity=True).sort_index()
            for k, f in fits.groupby("arm")}
    require(len(fits) == 100 and len(arms) == 5, "incomplete training pairs")
    for frame in arms.values():
        pd.testing.assert_index_equal(frame.index, arms["base"].index)
    early, late = arms["early8"], arms["late8"]
    crossing = (early.D >= .5) & (late.D <= -.5) & (early.mc_low > 0) & (late.mc_high < 0)
    counts = crossing.groupby(level=0).sum().reindex(["libras", "word"])
    compare(counts.values, [7, 9])
    # A seed identifier is resampled jointly across tasks and training conditions.
    boot = np.random.default_rng(31673).integers(0, 10, size=(20000, 10))
    print("\n2. Strong-penalty reversals:", counts.to_dict())
    for strength in ("1", "8"):
        delta = arms["early" + strength].D - arms["late" + strength].D
        shift = delta.groupby(level="seed").mean().to_numpy()
        limits = np.percentile(shift[boot].mean(axis=1), [2.5, 97.5])
        print(f"lambda={strength}: shift {shift.mean():.4f}, 95% interval {limits.round(4)}")
        compare(shift.mean(), {"1": 6.11, "8": 10.16}[strength], .005)
    fig = table("F2_intervention", FIGURES)
    for i, task in enumerate(("libras", "word"), 1):
        rows = fig[fig.task == i].set_index("seed").sort_index()
        for key, col in (("early8", "early"), ("base", "none"), ("late8", "late")):
            arm = arms[key].loc[task]
            compare(arm.D, rows["extra_" + col + "_pp"])
            compare(arm.baseline, rows["acc_" + col + "_pct"])
        for site in ("early", "late"):
            arm = arms[site + "8"].loc[task]
            conventional = arms["base"].loc[task]
            change = (arm.baseline - conventional.baseline).to_numpy()
            lo = np.percentile(change[boot].mean(axis=1), 2.5)
            variance = site + "_variance"
            require(lo < -2, "unexpected tolerance decision")
            require(arm[variance].mean() < conventional[variance].mean(), "variance check")
            print(f"{task} {site}: deterministic change {change.mean():.6f}, lower limit {lo:.4f}")
    compare(fits[["loss_only_hit", "margin_hit"]].sum(), [82, 87])


def selected_scores(frame, training, choice):
    index = frame[choice].to_numpy()
    require(set(index) <= {0, 1}, "unknown site")
    return np.where(index == 0, frame[training + "_early"], frame[training + "_late"])


def deployment():
    seeds = table("reference_seeds")
    contrasts = table("reference_contrasts").set_index(["task", "contrast"])
    fixed = table("F4_fixed_seeds", FIGURES).set_index(["task", "seed"]).sort_index()
    intervals = table("F4_fixed_intervals", FIGURES).set_index(["task", "site"])
    panel = table("F3_decision", FIGURES).set_index("task")
    controls = table("controls").groupby(["task", "arm"]).mean(numeric_only=True)
    summaries = json.loads((TABLES / "selected_contrasts.json").read_text(encoding="utf8"))
    order = ["train_old", "choose_after", "choose_before", "train_new", "total"]
    print("\n3. Table S7 in percentage points, before rounding")
    print("task", *order)
    for i, task in enumerate(TASKS, 1):
        f = seeds[seeds.task == task].set_index("seed", verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(f.index, fixed.loc[i].index)
        oo = selected_scores(f, "standard", "standard")
        po = selected_scores(f, "penalty", "standard")
        op = selected_scores(f, "standard", "penalty")
        pp = selected_scores(f, "penalty", "penalty")
        terms = np.stack([po - oo, pp - po, op - oo, pp - op, pp - oo])
        compare(terms[0] + terms[1], terms[4])
        compare(terms[2] + terms[3], terms[4])
        means = terms.mean(axis=1)
        compare(means, [contrasts.loc[(task, k), "mean"] for k in order])
        print(task, *(f"{value:+.9f}" for value in means))
        compare(means[-1], panel.loc[i, "sampled"])
        changes = {}
        for j, (site, col) in enumerate((("early", "kernel_pp"), ("late", "mixer_pp")), 1):
            changes[site] = f["penalty_" + site] - f["standard_" + site]
            compare(changes[site], fixed.loc[i, col])
            saved = contrasts.loc[(task, f"{site}_vs_{site}"), ["mean", "lo", "hi"]]
            compare(saved.values, intervals.loc[(i, j), TRIPLE].values)
        fixed_effect = (changes["late"] - changes["early"]).mean()
        compare(fixed_effect, contrasts.loc[(task, "fixed_interaction"), "mean"])
        compare(fixed_effect, [3.05, .89, 6.21][i - 1], .005)
        for alt in ("early", "split"):
            delta = controls.loc[(task, "late"), "selected"] - controls.loc[(task, alt), "selected"]
            result = summaries["late_minus_" + alt + "_selected"][task]
            compare(delta, result["mean"])
            cols = ["vs_" + alt, "lo_" + alt, "hi_" + alt]
            compare([delta, *result["ci"]], panel.loc[i, cols].values)
    split = summaries["late_minus_split_selected"]
    for group in ("wearable", "audio"):
        require(split[group]["ci"][0] < 0 < split[group]["ci"][1], "split comparison")
    require(split["emg"]["ci"][0] > 0, "EMG-only comparison")
    d = table("deployment").groupby(["task", "arm"]).empirical.mean().unstack()
    compare(d["B"] - d["A"], panel.loc[[1, 2], "sampled"])
    compare((d["D"] - d["C"]).mean(), .11, .005)
    readers = table("readouts")
    compare((readers.affine - readers.raw).mean(), -.27, .005)


def rankings():
    def hits(frame, rules, field="hit"):
        return [float(frame.loc[frame.method == rule, field].sum()) for rule in rules]
    original = table("ranking_by_seed")
    cars = original[original.dataset == "ncars"]
    require(set(cars.seed) == {42, 123, 999, 2027, 31415}, "N-CARS seeds")
    panel = table("held_out_rankings")
    results = [
        hits(cars, ["margin", "depth"]),
        hits(panel[panel.sites == 2], ["margin", "depth"]),
        hits(panel[panel.sites == 4], ["margin", "depth"]),
        hits(table("signed_risk"), ["signed", "margin"]),
        hits(table("induced_errors"), ["loss_only", "margin"], "net_hit"),
    ]
    compare(results, [[14, 14], [55, 53], [8, 10], [27, 28], [79, 80]])
    print("\n4 to 7. Correct rankings, including the four-site comparison:", results)


def pairs():
    results = table("six_pairs_by_seed")
    effects = table("six_pairs_effects").set_index(["ds", "fam"]).sort_index()
    require(set(results.seed) == {42, 123, 999, 2026, 7817}, "pair-selection seeds")
    wide = results.pivot(index=["ds", "fam", "seed"], columns="arm", values="direct")
    means = (wide["late"] - wide["none"]).groupby(level=[0, 1]).mean()
    compare(means, effects.direct)
    passed = effects[(effects.direct_lo > 0) & (effects.mf_lo > -2)]
    require(list(passed.index) == [("arabic", "crisp")], "unexpected pair-selection result")
    print("\n8. Selected contrasts (points)\n" + means.round(6).to_string())


def recorded_digits():
    raw = table("audiomnist")
    saved = table("audiomnist_contrasts").set_index(["view", "family", "contrast"])
    fig = table("F5_audiomnist", FIGURES).set_index(["family", "row"])
    require(set(raw.seed) == {42, 123, 999, 2026, 7817}, "AudioMNIST seeds")
    print("\n9. Clean AudioMNIST fixed-pair interaction and selected change")
    for i, family in enumerate(("pspike", "crisp"), 1):
        group = raw[(raw.view == "clean") & (raw.family == family)]
        arm = group.set_index(["arm", "seed"], verify_integrity=True).sort_index()
        cols = ["fixed_early", "fixed_late", "selected"]
        delta = arm.loc["late", cols] - arm.loc["none", cols]
        interaction = delta.fixed_late - delta.fixed_early
        compare(interaction.mean(), saved.loc[("clean", family, "interaction"), "mean"])
        compare(delta.mean(), fig.loc[i].loc[[1, 2, 7], "mean_pp"])
        if family == "pspike":
            require((interaction > 0).all(), "fixed-pair contrast")
            compare([interaction.mean(), delta.selected.mean()], [1.74, -.29], .005)
        print(f"{family}: {interaction.mean():+.6f}, {delta.selected.mean():+.6f}")


def figure_sources():
    """Check each embedded numeric matrix against its standalone CSV."""
    names = {
        "historical": "F1_historical", "intervention": "F2_intervention",
        "decision": "F3_decision", "fixed": "F4_fixed_seeds",
        "fixedCI": "F4_fixed_intervals", "audio": "F5_audiomnist",
        "rank": "S1_ranking", "prospective": "S2_prospective",
        "transfer": "S3_hits", "transferCI": "S3_difference",
        "reversal": "S4_reversal", "boundary": "S4_boundary",
        "confirm": "S5_hits", "confirmCI": "S5_difference",
        "votes": "S6_votes", "energy": "S6_energy",
    }
    source = (FIGURES / "make_nmi_figures.m").read_text(encoding="utf8")
    blocks = dict(re.findall(r"^D\.(\w+) = \[\n(.*?)^\];", source, re.M | re.S))
    require(set(blocks) == set(names), "figure matrix list changed")
    for key, name in names.items():
        rows = [[float(x) for x in row.split()] for row in blocks[key].split(";") if row.strip()]
        compare(rows, table(name, FIGURES).values, 1e-11)
    print(f"\n{len(blocks)} figure matrices agree with the CSV files.")


if __name__ == "__main__":
    historical()
    intervention()
    deployment()
    rankings()
    pairs()
    recorded_digits()
    figure_sources()
    print("\nAll checks passed for the aggregate records.")
