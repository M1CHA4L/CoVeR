"""Blind evaluation. Clips and human labels never enter the reward service."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from cover.real_robot.protocol import extract_obs_frame, pack_hilserl_frames, resolve_camera_keys


def validate_checkpoint(directory, step, episodes):
    if not directory or int(step) <= 0 or int(episodes) < 1:
        raise ValueError("Blind evaluation requires a checkpoint directory, a positive step and eval_n_trajs")
    path = Path(directory) / f"checkpoint_{step}"
    if not path.exists():
        raise FileNotFoundError(path)


def collect(env, act, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    obs, _ = env.reset()
    keys = resolve_camera_keys(obs, ("side_classifier", "wrist_1"), ("side_policy", "wrist_1"))
    frames = []
    assisted = False
    done = truncated = False
    while True:
        frames.append(tuple(extract_obs_frame(obs, k).copy() for k in keys))
        if done or truncated:
            break
        obs, _, done, truncated, info = env.step(act(obs))
        assisted |= "intervene_action" in info or bool(info.get("cover_had_intervention"))
    key = uuid4().hex
    row = {"episode_id": key, "clip": key + ".npy", "assisted": assisted, "steps": len(frames)-1}
    video = pack_hilserl_frames(frames, max_frames=len(frames), target_height=max(x.shape[0] for x in frames[0]))
    np.save(directory / row["clip"], video, allow_pickle=False)
    with (directory / "manifest.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def summarize(rows, labels):
    keys = [r["episode_id"] for r in rows if not r["assisted"]]
    wins = sum(labels.get(k) == "success" for k in keys)
    losses = sum(labels.get(k) == "failure" for k in keys)
    n = wins + losses
    return {"total": len(rows), "assisted": len(rows)-len(keys), "unresolved": len(keys)-n,
            "autonomous_labeled": n, "autonomous_successes": wins,
            "autonomous_success_rate": wins/n if n else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review", action="store_true", help="Display RGB recordings using OpenCV")
    opts = parser.parse_args()
    rows = [json.loads(line) for line in (opts.directory/"manifest.jsonl").read_text().splitlines()]
    path = opts.directory / "labels.jsonl"
    labels = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            labels[r["episode_id"]] = r["outcome"]
    if opts.review:
        import cv2
        choices = {ord("y"): "success", ord("n"): "failure", ord("a"): "ambiguous"}
        for row in rows:
            key = row["episode_id"]
            if labels.get(key) in ("success","failure"):
                continue
            clip = np.load(opts.directory / row["clip"], allow_pickle=False)
            title = "Y success | N failure | A ambiguous | R replay | Q quit"
            while True:
                for frame in clip:
                    cv2.imshow(title, frame[..., ::-1])
                    if cv2.waitKey(80) & 255 == ord("q"):
                        return
                button = cv2.waitKey(0) & 255
                if button == ord("q"):
                    return
                if button in choices:
                    labels[key] = choices[button]
                    with path.open("a") as f:
                        f.write(json.dumps({"episode_id": key, "outcome": labels[key]}) + "\n")
                    break
        cv2.destroyAllWindows()
    print(json.dumps(summarize(rows, labels), indent=2))


if __name__ == "__main__":
    main()
