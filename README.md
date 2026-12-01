# CoVeR

Online verification and replay correction for frozen vision-language rewards. This repository contains a single-task MuJoCo pilot for sparse binary rewards. A script handles approach and grasp, and LeRobot SAC learns lift and release. The instruction asks the robot to hold the cube at least 10 cm above its starting height at the end of the rollout. The simulator checks that the final lift is greater than 10 cm and the cube-to-pinch distance is less than 5 cm.

TOPReward with Qwen3-VL 2B scores two-view clips. Frozen ResNet-10 features support positive anchors, novel-candidate queries, and negative vetoes. The simulator answers selected yes/no queries. Historical audits can revoke stale positive rewards, and an old zero can become positive after direct confirmation. Random audits support propensity-weighted threshold updates and a conservative risk monitor. An optional hard gate treats every unverified positive as a potential error.

## Pilot results

Each run uses 80 rollouts. The verification arms share three existing successful clips.

| Seed | Method | True successes | False positives / issued positive rewards | Simulated queries |
| --- | --- | ---: | ---: | ---: |
| 19 | Frozen VLM | 27 | 18/26 | 0 |
| 19 | Previous verification and relabeling | 71 | 0/70 | 15 |
| 19 | Adaptive verification, 10% random-audit floor | 71 | 0/70 | 11 |
| 23 | Previous verification and relabeling | 50 | 0/50 | 15 |
| 23 | Adaptive verification, 10% random-audit floor | 50 | 0/49 | 8 |

At a 15% audit floor, the adaptive arm matched the previous arm on seed 19. With feedback delayed for 20 rollouts, both arms accumulated four false positives. Historical audits reduced the adaptive arm's final replay false positives to zero. One true positive was also revoked by neighborhood propagation. The separate 5% hard-gate run withheld 38 automatic rewards and reached 44 true successes. The pilot uses simulator labels and a single task; the observed error counts do not certify a 5% bound for the adaptive arm.

[Learning and replay curves](experiments/panda_lift/risk_comparison.png) · [Delayed-feedback log](experiments/panda_lift/risk_19_start20_final.csv) · [Diagnostic clip metadata](experiments/panda_lift/clips.csv)

## Reproduce

The experiment was run on Linux with Python 3.12 and MuJoCo EGL rendering. Use a PyTorch build supported by your GPU when running with `--device cuda`. The pinned LeRobot dependency is unmodified. The runner creates an independent SAC target encoder to match the reported pilot.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s experiments/panda_lift -p 'test*verify.py'
```

Download Qwen3-VL once. The frozen ResNet-10 backbone downloads on first use if it is absent from the Hugging Face cache.

```sh
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-VL-2B-Instruct",
    revision="89644892e4d85e24eaac8bacfd4f463576704203",
    local_dir="experiments/panda_lift/Qwen3-VL-2B-Instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
PY
```

Generate the diagnostic clips before training. The verification arms use the three held-cube clips as positive anchors.

```sh
export MUJOCO_GL=egl
python experiments/panda_lift/record.py
python experiments/panda_lift/compare.py risk --seed 19 --episodes 80 --threshold -15.01 --device cuda --tag rerun
python experiments/panda_lift/compare.py risk --seed 19 --episodes 80 --threshold -15.01 --device cuda --query-start 20 --tag rerun
python experiments/panda_lift/summarize_risk.py
```

The `rerun` tag preserves the archived CSVs. The summary script reads the archived results. Use `--hard-risk` for the conservative release gate and `--audit-probability 0.15` for the matched-rate comparison. Run `python experiments/panda_lift/score.py` to score the generated diagnostic clips.
