"""Fixed extra-query protocol. No candidate outcomes enter pool construction."""
import math

import numpy as np

TASKS = ("place_in_bin", "usb_insertion", "pick_cube", "stack_cube")
SEEDS = (211, 223, 227, 229, 233, 239)
NOVELTY, RANDOM, ZERO, FUTURE = ARMS = ("audit_novelty", "audit_random", "audit_zero", "audit_future")
DIRECT, INITIAL = FOLLOWUP = ("audit_confirmed", "selective_same_head")
HISTORY_TRUTH, ZERO_RAW = "audit_history_truth", "audit_zero_raw"
AUTONOMOUS = (NOVELTY, ZERO, HISTORY_TRUTH, ZERO_RAW)
SILENT = "audit_zero_silent"
NEW_SEEDS = (251, 257, 263, 269, 271, 277)
DEMO_LEVELS = (1, 3, 10)
WITH_EXTRA = (*ARMS, DIRECT, HISTORY_TRUTH, ZERO_RAW, SILENT)
CAP = 3


def freeze_pool(rows, confirmed, verifier, seed):
    """Input is only (raw binary reward, embedding) and the initial labels by episode."""
    cutoff = verifier.conformal_threshold(alpha=0.05)
    radius = verifier.effective_novelty_threshold()
    base, pool = [], []
    for ep, (raw, feature) in enumerate(rows, 1):
        if ep in confirmed:
            base.append(confirmed[ep])
            continue
        if not raw:
            base.append(0)
            continue
        mu, sd, novelty = verifier.head.predict(feature)
        if not all(math.isfinite(x) for x in (mu, sd, novelty)):
            raise ValueError("Invalid verifier output")
        keep = verifier.head.alphas is None or (mu-verifier.lcb_beta*sd > cutoff and novelty <= radius)
        base.append(int(keep))
        if keep:
            pool.append({"episode":ep, "novelty":float(novelty)})
    order = sorted(pool, key=lambda r:(-r["novelty"], r["episode"]))
    n = min(CAP, len(pool))
    rng = np.random.default_rng(seed+15241)
    random_eps = [pool[i]["episode"] for i in rng.choice(len(pool), n, replace=False)]
    return dict(base=base, pool=pool, novelty=[r["episode"] for r in order[:n]], random=random_eps)


def rewards(arm, raw, base, labels):
    """Keep the initial historical classifier fixed. Only reviewed items can override it."""
    if arm not in WITH_EXTRA or len(raw) != len(base):
        raise ValueError("Unknown audit protocol or inconsistent history")
    if arm == FUTURE:
        return list(raw)
    if arm == DIRECT:
        return [labels.get(ep, old) for ep, old in enumerate(raw, 1)]
    if arm == HISTORY_TRUTH and set(labels) != set(range(1,len(base)+1)):
        raise ValueError("History diagnostic requires all terminal labels")
    return [labels.get(ep, 0 if arm in (ZERO,ZERO_RAW,SILENT) else kept) for ep, kept in enumerate(base, 1)]
