# CoVeR

CoVeR studies delayed verification of visual success rewards and replay repair in off-policy robot reinforcement learning. A frozen vision-language model scores task clips. Delayed outcome confirmations correct recorded rewards and can fit a lightweight verifier for future clips. The research goal is to reuse task demonstrations and reduce data collection specifically for a reward classifier.

The [UR7e runbook](experiments/real_ur7e/README.md) covers the preflight and shadow workflow. The [experiment index](docs/evidence.md) covers recent evidence and limitations.

The attribution experiment uses 15 scripted demonstrations per task and seed, including five successful clips used as positive anchors. The raw VLM uses zero additional confirmations. The three feedback arms share eight simulator-provided outcomes from the first 25 episodes and train for a further 55 episodes. Human annotation time has yet to be measured. The primary metric is the mean true success rate over the final ten evaluations. Each run also records how many issued positive rewards are false and how many genuine successes receive a positive reward.

```bash
python experiments/core_recovery/run_decoupled_core_control.py \
  --output results/recovery_attribution --tasks usb_insertion place_in_bin \
  --seeds 29 31 37 41 43 47 --feature-backend qwen_visual \
  --termination-mode env_horizon --no-bootstrap-on-trunc \
  --arms raw_vlm confirmed_only linear_full relabel_guarded_insample
```

## Directory Layout

```text
CoVeR/
├── pyproject.toml                  # Editable Python package ("cover", src layout)
├── src/cover/                      # Reusable CoVeR core library & environments
│   ├── paths.py                    # Centralized data/model/results paths (COVER_* env overrides)
│   ├── verify.py                   # Replay verifier base & Terminal state records
│   ├── risk_verify.py              # Online false-positive risk controller & RiskAwareRewards
│   ├── online_head_verify.py       # DualSpeedCoVeR & FastDualKernelEnsemble (LOO-GP novelty)
│   ├── conformal_purify.py         # ConformalPurifier, epistemic TD weights, reverse sweep queues
│   ├── ood_ppl.py                  # Binary decision-token logits & OOD-inflated perplexity gate
│   ├── rl_sac.py                   # MultiStepSAC & RLPD batch iterators
│   ├── policy_study.py             # Finite-action USB benchmark utilities
│   ├── usb_perception.py           # Qwen3-VL TOPReward scorer & feature pooling
│   ├── usb_rollouts.py             # Shared USB camera & rollout helpers
│   ├── visual_features.py          # DINOv2 / CLIP / ResNet10 frozen terminal visual backbones
│   ├── lighting_utils.py           # Lighting & specular-glare perturbations (USB study)
│   └── envs/                       # Standalone Franka tabletop MuJoCo scenes
│       ├── panda_usb_insertion.py  # Registered as cover/PandaUSBInsertion-v0
│       ├── tabletop_envs.py        # usb_insertion, pick_cube, push_cube, place_in_bin, stack_cube
│       └── assets/                 # Custom XMLs with runtime Gym-HIL mesh lookup
├── experiments/                    # Reproducible experiment & visualization scripts
│   ├── multitask_sim/              # 5-scenario x 10-seed neutral-light MuJoCo HiL-SERL benchmark
│   ├── ppl_ablation/               # VLM perplexity overconfidence & OOD-PPL offline/closed-loop ablations
│   ├── roborewardbench/            # 5-task & all-13-task real-robot RoboRewardBench evaluation
│   ├── usb_insertion/              # 25-step USB insertion, reverse-prop study, 3D viewer demos
│   └── panda_lift/                 # Original Panda lift verification & plotting scripts
├── tests/                          # Standalone unittest suite (core + env + migration checks)
└── results/                        # Curated JSON, CSV, and PNG summaries
    ├── roborewardbench_all13/
    ├── multitask_sim/
    ├── ppl_ablation/
    └── audit_ablation/
```

## External Dependencies & Cache Overrides

`lerobot` and `gym_hil` are used strictly as external Python dependencies with external assets and data configured through paths. Heavy read-only weights (`Qwen3-VL-2B-Instruct`), RoboRewardBench video corpora (679 videos), and `.npz` feature dumps remain in `.cache` by default and can be relocated via environment variables defined in [src/cover/paths.py](src/cover/paths.py):

- `COVER_MODEL_PATH`: Local path to `Qwen3-VL-2B-Instruct`
- `COVER_ROBOREWARD_CACHE`, `COVER_ROBOREWARD_5TASKS_CACHE`, `COVER_ROBOREWARD_PILOT_CACHE`: RoboRewardBench video/feature caches
- `COVER_USB_DATASET`: Cached `dataset_dinov2.npz` for finite-action USB scripts
- `COVER_PPL_LOGITS`: Cached `logits_all13.npz` from Qwen3-VL decision-token diagnostic
- `COVER_MULTITASK_CACHE`, `COVER_PPL_CACHE`: Output/summary directories (default inside `results/`)

## Quick Start

Install compatible Gym-HIL and LeRobot checkouts in the simulation environment. For Qwen runs, set `COVER_MODEL_PATH` to the local model directory. CoVeR resolves the bundled simulation scenes against the installed Gym-HIL assets. `COVER_GYM_HIL_ASSETS` overrides that location, and `COVER_UR_SIM_ASSETS` provides an optional UR scene asset directory containing `meshes/`.

To rerun the paired USB comparison with locally cached Qwen and ResNet-10 weights:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl \
  python experiments/usb_insertion/compare_rewards.py --out runs/usb-paired --seeds 19 23 29 31
```


Install editable in the `gym_hil` environment:

```bash
python -m pip install --no-build-isolation --no-deps -e .
```

With the package installed and optional UR meshes configured, run the unit and migration tests:

```bash
MUJOCO_GL=egl python -m unittest discover -s tests -v
```

Run offline & closed-loop benchmarks:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python experiments/ppl_ablation/eval_offline_ppl_all13.py

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MUJOCO_GL=egl \
  python experiments/ppl_ablation/run_sim_ppl_ablation.py --seeds 29 --resume
```

## Technical Report and Experiment Log

The [Chinese report source](docs/cover-technical-report.tex) records earlier experiments. [Recent results](docs/evidence.md) cover the guided rollouts and paired USB comparison.

A detailed record of protocol decoupling fixes, guarded residual/LOO gating ablations, feature-choice trade-offs, remaining issues, and reproduction commands is maintained in [PAPER_REVISIONS.md](PAPER_REVISIONS.md).
