"""Export the matched audit experiment. Keep closed-loop and offline evidence separate."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.visual_audit import gain_query as g

LIVE_METHODS = ("static", *g.METHODS)


def check_schedules(base, log):
    if len(base) != 100 or base[:60] != log[:60]:
        raise ValueError("Mismatched 60-episode prefix")
    for ep, (a, b) in enumerate(zip(base, log, strict=True), 1):
        if b["ep"] != ep or (a["start"], a["interventions"]) != (b["start"], b["interventions"]):
            raise ValueError("Unpaired rollout schedule")


def check_panels(panels, forbidden):
    starts = sum(panels.values(), [])
    if len(starts) != len(set(starts)) or set(starts).intersection(forbidden):
        raise ValueError("Query panels are not independent of evaluation/training or each other")


def tracking(events):
    result = {}
    for side in ("before", "after"):
        pairs = [(e["eval_"+side], e["true_gap"]) for e in events]
        result[side+"_false"] = sum(int(x > 0 and y <= 0) for x,y in pairs)
        result[side+"_opposite"] = sum(int(x > 0 and y < 0) for x,y in pairs)
        result[side+"_missed"] = sum(int(x <= 0 and y > 0) for x,y in pairs)
        result[side+"_mae_pp"] = 100*sum(abs(x-y) for x,y in pairs)/len(pairs)
    return result


def mixed(stats, random_expectation):
    """Expected linear metrics with a 10% shared probability of uniform audit."""
    return {k: .9*v + .1*random_expectation[k] for k,v in stats.items()}


def clustered_auc(rows, scores, runs=None):
    """AUROC for failure to validate progress, with task-stratified run bootstrap."""
    keys = [(r["task"], r["seed"]) for r in rows]
    units = sorted(set(keys if runs is None else runs))
    ids = np.array([units.index(k) for k in keys])
    pos = np.array([r["true"] <= 0 for r in rows])
    x = np.round(np.asarray(scores, dtype=float), decimals=10)
    if not pos.any() or pos.all() or x.shape != pos.shape or not np.isfinite(x).all():
        raise ValueError("Need valid scores and both classes")
    # A positive case should rank above an actual improvement. Count ties as half.
    a, b = x[pos, None], x[~pos]
    wins = (a > b) + .5*(a == b)
    rng = np.random.default_rng(85731)
    w = np.zeros((10000, len(units)))
    for task in sorted({t for t, _ in units}):
        idx = [i for i, (t, _) in enumerate(units) if t == task]
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1./len(idx)), size=len(w))
    wp, wn = w[:, ids[pos]], w[:, ids[~pos]]
    denom = wp.sum(1)*wn.sum(1)
    num = ((wp @ wins)*wn).sum(1)
    lo, hi = np.quantile(num[denom > 0]/denom[denom > 0], [.025,.975])
    return float(wins.mean()), float(lo), float(hi)


def warning_scores(rows, bank):
    """Exploratory check before querying. Selection uses only the ranking panel."""
    claims = [r for r in rows if r["rank_before"] > 0]
    runs = [(r["task"], r["seed"]) for r in rows]
    out = []
    for criterion in ("nonpositive", "strict_drop"):
        subset = [r for r in claims if criterion == "nonpositive" or r["true"] != 0]
        warnings = sum(r["true"] <= 0 for r in subset)
        if warnings in (0, len(subset)):
            continue
        signals = dict(cf=[r["cf_max"] for r in subset],
                       cf_fraction=[r["cf_max"]/r["rank_before"] for r in subset],
                       small_gain=[-r["rank_before"] for r in subset])
        for m in ("risk", "shift"):
            signals[m] = [max(x[m] for x in r["alternatives"]) for r in subset]
        for signal, scores in signals.items():
            auc, lo, hi = clustered_auc(subset, scores, runs)
            out.append(dict(bank=bank, criterion=criterion, signal=signal,
                            claims=len(subset), warnings=warnings, auc=auc, ci_lo=lo, ci_hi=hi))
    return out


def live_rows(d):
    baseline = d["arms"]["static"]
    panels = d["audit_panels"]
    forbidden = d["probe_starts"]+d["held_starts"]+d["eval_starts"]+d["demo_ids"]
    check_panels(panels, forbidden + [r["start"] for r in baseline["log"]])
    if (len(d["initial_queries"]) != 6 or set(d["arms"]) != set(LIVE_METHODS)
            or set(panels) != {"60","70","80","90"} or any(len(x) != 12 for x in panels.values())):
        raise ValueError("Missing query or condition")
    result = []
    for method in LIVE_METHODS:
        a = d["arms"][method]
        check_schedules(baseline["log"], a["log"])
        events = a["events"]
        labels = [e for e in events if "index" in e]
        if (a["queries"] != len(labels) or len(labels) != (0 if method == "static" else 4)
                or [e["ep"] for e in events] != [60,70,80,90]
                or any(e["choices"][method] != e["index"] or not 0 <= e["index"] < 12 for e in labels)
                or a["actor_steps"] != baseline["actor_steps"] or not a["actor_steps"]
                or a["held"]["n"] != 12 or a["probe_n"] != 24 or a["last5_n"] != 45
                or a["autonomous_n"] != 40 or any(x["interventions"] for x in a["log"][60:])
                or a["probe"] != a["panels"][-1]["success"]
                or a["last5"] != sum(x["terminal"] for x in a["curve"][-5:])):
            raise ValueError(f"Incomplete comparison: {method}")
        result.append(dict(task=d["task"], seed=d["seed"], method=method,
                           queries=len(labels), wrong_hits=sum(e["predicted"]!=e["label"] for e in labels),
                           held=a["held"]["terminal"], held_n=12, held3=a["held"]["held3"],
                           probe=a["probe"], probe_n=24, last5=a["last5"], last5_n=45,
                           autonomous=a["autonomous"], autonomous_n=40, fp=a["fp"], fn=a["fn"],
                           **tracking(events)))
    return result


def write_rows(path, rows):
    with path.open("w",newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def export(root, seeds):
    fingerprint = sha256(Path(g.__file__).read_bytes()).hexdigest()
    offline, live, sources = [], [], set()
    warnings = []
    for name, count in (("main",300), ("demo",180), ("case",12)):
        d = json.loads((root/f"{name}.json").read_text())
        if d["rules_sha"] != fingerprint or len(d["rows"]) != count:
            raise ValueError("Different scoring implementation or number of folds")
        if name != "case":
            warnings.extend(warning_scores(d["rows"], name))
        variants = {"fixed":d["overall"]["methods"]}
        if "at_original_times" in d:
            variants["previous_timing"] = d["at_original_times"]
        if "resampling" in d:
            variants["resplit_mean"] = d["resampling"]["mean_per_split"]
        for split, methods in variants.items():
            for m, stats in methods.items():
                if m in g.METHODS:
                    # Additional sensitivity analysis, not the primary selector.
                    offline.append(dict(bank=name, split=split, method=m, uniform_probability=.1,
                                        folds=count, **mixed(stats, methods["uniform"])))
                offline.append(dict(bank=name, split=split, method=m, uniform_probability=0.,
                                    folds=count, **stats))
    write_rows(root/"offline.csv", offline)
    write_rows(root/"warning.csv", warnings)
    if not seeds:
        return
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated training seed")
    for seed in seeds:
        doc = json.loads((root/"live"/f"place_in_bin_seed{seed}.json").read_text())
        if doc["rules_sha"] != fingerprint or doc["seed"] != seed or doc["task"] != "place_in_bin":
            raise ValueError("Wrong live run or selector revision")
        sources.add((doc["source"],doc["runner_sha"]))
        live.extend(live_rows(doc))
    if len(sources) != 1:
        raise ValueError("Mixed training revisions")
    write_rows(root/"live.csv",live)
    pooled = []
    for method in LIVE_METHODS:
        rows = [r for r in live if r["method"] == method]
        values = {k:sum(r[k] for r in rows)/(len(rows) if k.endswith("mae_pp") else 1)
                  for k in live[0] if k not in ("seed","task","method")}
        pooled.append(dict(method=method, **values))
        print(method, {k:values[k] for k in ("held","probe","last5","autonomous","fp","fn")})
    write_rows(root/"live_pooled.csv",pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/ungated_gain_audit"))
    parser.add_argument("--seeds", nargs="*", type=int, default=(251,283))
    args = parser.parse_args()
    export(args.root,args.seeds)
