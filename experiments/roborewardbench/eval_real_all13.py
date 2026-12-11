"""Evaluate CoVeR 1.0/2.0/3.0 across all 13 evaluable real-world RoboRewardBench tasks (679 videos x 10 seeds)."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_real_5tasks import (  # noqa: E402
    ReplayArray,
    SingleViewViT,
    clf_metrics,
    conformal_purify,
    predict_conformal,
)
from pilot import grouped_split, video_frames  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR, FastDualKernelEnsemble
from cover.paths import (
    MODEL_PATH,
    ROBOREWARD_5TASKS_CACHE as FIVE_TASKS_CACHE,
    ROBOREWARD_ALL13_CACHE,
)
from cover.risk_verify import RiskAwareRewards
from cover.usb_perception import USBScorer, VIDEO_KEY

ALL13_TASKS = {
    "stanford_hydra_dataset_converted_externally_to_rlds": ("stanford_hydra_toast", "make a piece of toast with the oven."),
    "berkeley_autolab_ur5": ("berkeley_ur5_bottle", "put the ranch bottle into the pot"),
    "austin_sirius_dataset_converted_externally_to_rlds": ("austin_franka_gear", "insert the blue gear onto the right peg, followed by the red gear."),
    "berkeley_rpt_converted_externally_to_rlds": ("berkeley_rpt_stack", "stack cube."),
    "roboturk": ("roboturk_laundry", "layout laundry"),
    "tokyo_u_lsmo_converted_externally_to_rlds": ("tokyo_lsmo_pen", "avoid obstacle and reach the blue pen"),
    "ucsd_pick_and_place_dataset_converted_externally_to_rlds": ("ucsd_pick_pot_sink", "place the pot in the sink"),
    "ucsd_kitchen_dataset_converted_externally_to_rlds": ("ucsd_kitchen_bowl", "put the bowl inside the kitchen cabinet."),
    "berkeley_mvp_converted_externally_to_rlds": ("berkeley_mvp_push", "push wooden cube"),
    "berkeley_fanuc_manipulation": ("berkeley_fanuc_box", "pick up the object and place it in the box."),
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": ("cmu_pickup_yellow", "pick up yellow block."),
    "utokyo_pr2_tabletop_manipulation_converted_externally_to_rlds": ("utokyo_pr2_bread", "picking a bread"),
    "cmu_play_fusion": ("cmu_play_radish", "pick radish and place in pink bowl"),
}


def read_url(url: str) -> bytes:
    with urlopen(url, timeout=30) as response:
        return response.read()


def prepare_all13(out_root: Path):
    """Fetch metadata for all 13 evaluable real tasks, reuse cached videos, and download missing ones."""
    out_root.mkdir(parents=True, exist_ok=True)
    pilot_manifest = json.loads((FIVE_TASKS_CACHE / "manifest.json").read_text())
    repo = pilot_manifest["repo"]
    revision = pilot_manifest["revision"]
    manifest_path = out_root / "manifest.json"
    if manifest_path.is_file():
        rows = json.loads(manifest_path.read_text())["rows"]
    else:
        prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/test/"
        metadata = [json.loads(line) for line in read_url(prefix + "metadata.jsonl").splitlines()]
        rows = []
        for row in metadata:
            source = row["file_name"].split("/")[0]
            pair = ALL13_TASKS.get(source)
            if pair is not None and pair[1] == row["task"].strip().lower():
                rows.append({"source": source, **{k: row[k] for k in ("file_name", "task", "reward")}})
        manifest_path.write_text(
            json.dumps({"repo": repo, "revision": revision, "rows": rows}, indent=2) + "\n", encoding="utf-8"
        )

    prefix = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/test/"
    for row in rows:
        key = row["file_name"]
        dst = out_root / "videos" / key
        src5 = FIVE_TASKS_CACHE / "videos" / key
        if not dst.is_file() and src5.is_file() and src5.stat().st_size > 0:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src5.resolve())

    missing = [
        r for r in rows if not ((out_root / "videos" / r["file_name"]).is_file() and (out_root / "videos" / r["file_name"]).stat().st_size > 0)
    ]
    if missing:
        print(f"Downloading {len(missing)} additional real videos into {out_root / 'videos'}...", flush=True)

        def download(row):
            key = row["file_name"]
            path = out_root / "videos" / key
            if path.is_file() and path.stat().st_size > 0:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            for attempt in range(4):
                try:
                    with urlopen(prefix + quote(key, safe="/"), timeout=30) as resp, part.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                    break
                except (TimeoutError, URLError) as exc:
                    if (isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429) or attempt == 3:
                        raise
                    time.sleep(1 + attempt)
            if not part.stat().st_size:
                raise RuntimeError(f"Empty video: {key}")
            part.replace(path)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for n, _ in enumerate(pool.map(download, missing), start=1):
                if n % 50 == 0 or n == len(missing):
                    print(f"Downloaded {n}/{len(missing)}", flush=True)
    print("All-13 counts:", dict(Counter(ALL13_TASKS[r["source"]][0] for r in rows)), flush=True)
    return rows


def extract_features_all13(out_root: Path, rows: list[dict]):
    feat_path = out_root / "features_all13.npz"
    if feat_path.is_file():
        with np.load(feat_path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    rows5 = json.loads((FIVE_TASKS_CACHE / "manifest.json").read_text())["rows"]
    with np.load(FIVE_TASKS_CACHE / "features_all.npz", allow_pickle=False) as f5:
        cache5 = {
            r["file_name"]: (float(f5["scores"][i]), f5["qwen_vl"][i], f5["dinov2"][i])
            for i, r in enumerate(rows5)
        }

    scores = np.empty(len(rows), dtype=np.float64)
    f_qwen = np.empty((len(rows), 8192), dtype=np.float32)
    f_dino = np.empty((len(rows), 1920), dtype=np.float32)

    need_idx = []
    for i, r in enumerate(rows):
        hit = cache5.get(r["file_name"])
        if hit is not None:
            scores[i], f_qwen[i], f_dino[i] = hit
        else:
            need_idx.append(i)

    print(f"Reused {len(rows) - len(need_idx)} cached videos; decoding & scoring {len(need_idx)} new videos...", flush=True)
    if need_idx:
        from lerobot.lerobot_types import TransitionKey

        clips = {i: video_frames(out_root / "videos" / rows[i]["file_name"]) for i in need_idx}

        scorer = USBScorer(MODEL_PATH, torch.device("cuda"))
        with torch.inference_mode():
            for n, i in enumerate(need_idx, start=1):
                frames = torch.from_numpy(clips[i]).permute(0, 3, 1, 2).unsqueeze(0)
                obs = scorer.encoder({
                    TransitionKey.OBSERVATION: {VIDEO_KEY: frames},
                    TransitionKey.COMPLEMENTARY_DATA: {"task": rows[i]["task"]},
                })[TransitionKey.OBSERVATION]
                scorer._last_pooler_output = None
                scores[i] = float(scorer.model.compute_reward(obs).item())
                og = scorer._last_pooler_output
                t, h, w = obs["observation.topreward.video_grid_thw"][0].tolist()
                last = og.float().reshape(int(t), int(h) // 2, int(w) // 2, -1)[-1]
                pooled = F.adaptive_avg_pool2d(last.permute(2, 0, 1), (2, 2)).flatten()
                f_qwen[i] = F.normalize(pooled, dim=0).cpu().numpy().astype(np.float32)
                if n % 50 == 0 or n == len(need_idx):
                    print(f"Qwen3-VL scored {n}/{len(need_idx)}", flush=True)
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

        bb_dino = SingleViewViT("dinov2", "cuda")
        for i in need_idx:
            f_dino[i] = bb_dino(clips[i])
        del bb_dino
        gc.collect()
        torch.cuda.empty_cache()

    data = {"scores": scores, "qwen_vl": f_qwen, "dinov2": f_dino}
    np.savez_compressed(feat_path, **data)
    return data


def run_benchmark_all13(rows: list[dict], data: dict):
    labels = np.array([r["reward"] == 5 for r in rows])
    near_mask = np.array([r["reward"] == 4 for r in rows])
    scores = data["scores"]
    arms = (
        "raw_vlm",
        "knn_cover_v1",
        "cover_v2_targeted",
        "cover_v3_active_conformal",
        "cover_v3_delayed10",
    )
    all_rows = []
    for bb in ("dinov2", "qwen_vl"):
        F_mat = data[bb]
        for src in sorted(ALL13_TASKS):
            tname = ALL13_TASKS[src][0]
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2)

            for seed in range(19, 29):
                for budget in (8, 16):
                    rng = np.random.default_rng(seed)
                    order = rng.permutation(stream)
                    eff_budget = min(budget, len(order))
                    slots = set(rng.choice(len(order), eff_budget, replace=False).tolist())
                    for arm in arms:
                        if arm == "cover_v3_delayed10" and budget != 16:
                            continue
                        rep = ReplayArray(len(order))
                        iss = np.zeros(len(order), dtype=bool)
                        queries = hist_q = revoked = peak_rfp = 0

                        if arm == "raw_vlm":
                            for t, idx in enumerate(order):
                                r = int(scores[idx] > threshold)
                                rep.rewards[t] = r
                                iss[t] = bool(r)
                            h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
                        elif arm == "knn_cover_v1":
                            cov = RiskAwareRewards(radius, 0.1, gray_width=0.5, gray_probability=1.0)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            for t, idx in enumerate(order):
                                pr = cov.propose(F_mat[idx], scores[idx], threshold)[0]
                                conf = None
                                if t in slots:
                                    queries += 1
                                    cand = cov.history_candidate(rep)
                                    if cand is None:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf)
                                        pr = conf
                                    else:
                                        cov.confirm_history(cand, int(labels[order[cand.index]]))
                                        hist_q += 1
                                    rv, _ = cov.relabel(rep)
                                    revoked += rv
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                            h_pred = np.array([cov.propose(F_mat[i], scores[i], threshold)[0] for i in held], dtype=bool)
                        elif arm == "cover_v2_targeted":
                            cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            for t, idx in enumerate(order):
                                pr = cov.propose(F_mat[idx], scores[idx], threshold)[0]
                                conf = None
                                if t in slots:
                                    queries += 1
                                    cand = cov.history_candidate(rep)
                                    if cand is None:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                                        pr = conf
                                    else:
                                        cov.confirm_history(cand, int(labels[order[cand.index]]))
                                        hist_q += 1
                                    rv, _ = cov.relabel(rep)
                                    revoked += rv
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                            h_pred = np.array([cov.propose(F_mat[i], scores[i], threshold)[0] for i in held], dtype=bool)
                        else:
                            delay = 10 if arm == "cover_v3_delayed10" else 0
                            cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
                            for a_vec in e:
                                cov.add_label(a_vec, 1)
                            pending = []
                            pending_idx = set()
                            hist_interval = max(2, len(order) // max(1, eff_budget // 2))
                            for t, idx in enumerate(order):
                                due = [p for p in pending if p[0] <= t]
                                pending = [p for p in pending if p[0] > t]
                                for _, r_t, fv, tr_lbl, is_h, pr_was in due:
                                    pending_idx.discard(r_t)
                                    cov.terminals[r_t].confirmed_label = tr_lbl
                                    if is_h:
                                        cov.confirm_history(cov.terminals[r_t], tr_lbl)
                                    else:
                                        cov.add_label(fv, tr_lbl, hard=(pr_was != tr_lbl))
                                    revoked += conformal_purify(cov, rep)

                                pr, prob, _ = cov.propose(F_mat[idx], scores[idx], threshold)
                                conf = None
                                want_cur = prob >= 0.99 or (pr == 1 and rng.random() < prob)
                                if queries < eff_budget and want_cur:
                                    queries += 1
                                    if delay == 0:
                                        conf = int(labels[idx])
                                        cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                                        pr = conf
                                        revoked += conformal_purify(cov, rep)
                                    else:
                                        pending.append((t + delay, t, F_mat[idx], int(labels[idx]), False, pr))
                                        pending_idx.add(t)
                                elif queries < eff_budget and (t % hist_interval == 0):
                                    cand = cov.history_candidate(rep)
                                    if cand is not None and cand.index not in pending_idx:
                                        queries += 1
                                        hist_q += 1
                                        h_truth = int(labels[order[cand.index]])
                                        if delay == 0:
                                            cov.confirm_history(cand, h_truth)
                                            revoked += conformal_purify(cov, rep)
                                        else:
                                            pending.append((t + delay, cand.index, cand.feature, h_truth, True, 1))
                                            pending_idx.add(cand.index)
                                rep.rewards[t] = pr
                                cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
                                iss[t] = bool(pr)
                                cur_rfp = int(np.count_nonzero((rep.rewards[: t + 1] >= 0.5) & ~labels[order[: t + 1]]))
                                peak_rfp = max(peak_rfp, cur_rfp)

                            for _, r_t, fv, tr_lbl, is_h, pr_was in pending:
                                cov.terminals[r_t].confirmed_label = tr_lbl
                                if is_h:
                                    cov.confirm_history(cov.terminals[r_t], tr_lbl)
                                else:
                                    cov.add_label(fv, tr_lbl, hard=(pr_was != tr_lbl))
                            if pending:
                                revoked += conformal_purify(cov, rep)
                            h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)

                        m_iss = clf_metrics(iss, labels[order])
                        m_rep = clf_metrics(rep.rewards >= 0.5, labels[order])
                        m_hld = clf_metrics(h_pred, labels[held])
                        all_rows.append({
                            "backbone": bb,
                            "task": tname,
                            "seed": seed,
                            "budget": budget,
                            "eff_budget": eff_budget,
                            "arm": arm,
                            "queries": queries,
                            "history_queries": hist_q,
                            "revoked": revoked,
                            "peak_replay_fp": peak_rfp if peak_rfp else m_rep["fp"],
                            "issued_fp": m_iss["fp"],
                            "replay_fp": m_rep["fp"],
                            "replay_tp": m_rep["tp"],
                            "replay_true": m_rep["true_pos"],
                            "holdout_acc": m_hld["acc"],
                            "holdout_f1": m_hld["f1"],
                            "holdout_fp": m_hld["fp"],
                            "holdout_tp": m_hld["tp"],
                            "holdout_true": m_hld["true_pos"],
                            "holdout_near_miss_fp": int((h_pred & near_mask[held]).sum()),
                        })
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROBOREWARD_ALL13_CACHE)
    args = parser.parse_args()

    rows = prepare_all13(args.output)
    data = extract_features_all13(args.output, rows)
    bench_rows = run_benchmark_all13(rows, data)

    with (args.output / "all13_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(bench_rows[0]))
        w.writeheader()
        w.writerows(bench_rows)

    keys = (
        "queries", "revoked", "peak_replay_fp", "issued_fp", "replay_fp",
        "replay_tp", "replay_true", "holdout_acc", "holdout_f1", "holdout_fp", "holdout_tp", "holdout_true", "holdout_near_miss_fp",
    )
    agg = defaultdict(list)
    by_task = defaultdict(list)
    for r in bench_rows:
        agg[(r["backbone"], r["budget"], r["arm"])].append(r)
        if r["budget"] == 16 and r["backbone"] == "dinov2" and r["arm"] in ("raw_vlm", "cover_v2_targeted", "cover_v3_active_conformal"):
            by_task[(r["task"], r["arm"])].append(r)

    summary_agg = {
        f"{bb}_B{b}_{arm}": {k: float(np.mean([x[k] for x in grp])) for k in keys}
        for (bb, b, arm), grp in sorted(agg.items())
    }
    summary_task = {
        f"{t}__{arm}": {k: float(np.mean([x[k] for x in grp])) for k in keys}
        for (t, arm), grp in sorted(by_task.items())
    }
    out = {"total_videos": len(rows), "num_tasks": len(ALL13_TASKS), "aggregate": summary_agg, "per_task_dinov2_b16": summary_task}
    (args.output / "all13_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== RoboRewardBench ALL 13 Real Tasks x 10 Seeds Aggregate ===", flush=True)
    for k, v in summary_agg.items():
        print(
            f"{k:42s} | q={v['queries']:4.1f} rev={v['revoked']:4.1f} | "
            f"issFP={v['issued_fp']:4.1f} repFP={v['replay_fp']:4.1f} (pk={v['peak_replay_fp']:4.1f}) | "
            f"hldAcc={v['holdout_acc']:.3f} hldF1={v['holdout_f1']:.3f} hldFP={v['holdout_fp']:4.1f} nearFP={v['holdout_near_miss_fp']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
