# SARA

**Selective Auditing and Reward Adaptation for Online Robot Learning**

When a robot earns more reward, is it getting better at the task? SARA selects episodes for a yes/no success check and uses the answers to correct visual rewards during training.

The project was previously called CoVeR. The Python package (`cover`), environment variables (`COVER_*`), and historical experiment identifiers keep their original names.

## How the visual SAC experiment works

1. A frozen Qwen3-VL-2B-Instruct model scores dual-camera rollout clips. Successful demonstration clips establish a task threshold. A small sample of early outcomes provides labels for the online verification head.
2. The [auditor](src/cover/bidirectional_audit.py) ranks recent unconfirmed episodes by predicted error risk. A selected episode receives a binary success label. In simulation, the environment supplies this answer.
3. The [verification head](src/cover/online_head_verify.py) updates from confirmed outcomes. The experiment controls whether those updates also change terminal rewards in [replay](src/cover/pixel_sac.py).

**Taking control of the robot does not label the outcome.** In the visual SAC benchmark, only the overridden steps also enter the demonstration sampling pool. The head evaluates the final outcome independently. Assisted and autonomous episodes share the same audit threshold and directional relabeling rules. Autonomous evaluation excludes assisted episodes.

## Setup

Use a Linux environment with the LeRobot SAC and TOPReward modules, PyTorch, MuJoCo, and the vision dependencies available. The minimal package dependencies in `pyproject.toml` cover only part of the experiment stack. The original `requirements.txt` belongs to the [Panda pilot](https://github.com/M1CHA4L/CoVeR/tree/d24d95eeae17050bcc72a84c7c0df624656693e0).

Keep a `gym-hil` checkout alongside this repository. The three relative links in [the MuJoCo assets](src/cover/envs/assets) resolve into `../gym-hil/gym_hil/assets`. UR7e simulations also require local meshes in `src/cover/envs/assets/ur7e/meshes/`.

Run commands from the project root in the prepared Python environment.

```bash
python -m pip install --no-build-isolation --no-deps -e .
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
python -m unittest discover -s tests -v
```

For training, use a CUDA host with cached ResNet-10 weights and set `COVER_MODEL_PATH` to the local Qwen3-VL-2B-Instruct directory. See [paths.py](src/cover/paths.py) for the other cache settings. Model weights, demonstrations, probe features, and new run outputs stay local.

## Run the six-arm replay study

The [runner](experiments/visual_audit/run_sara_history_sac_ablation.py) uses dual-camera RLPD SAC with ten demonstrations, a 50% demonstration sampling share and no behavior cloning. Arms B–F start from a shared 12-episode prefix with six checked outcomes. Each has up to eight subsequent checks. Oracle arms are simulation controls.

| Arm | Terminal reward and replay treatment |
| --- | --- |
| A | Simulator truth throughout training |
| B | SARA updates future predictions only |
| C | SARA online predictions with simulator correction of historical labels |
| D | SARA with automatic historical relabeling |
| E | D plus prioritized reverse replay of changed trajectories |
| F | D plus TD weights based on reward credibility |

Start with one task and one seed.

```bash
python -m experiments.visual_audit.run_sara_history_sac_ablation \
  --task place_in_bin --seeds 251 --device cuda --episodes 100 \
  --out results/local/bin --resume
```

Run the full grid across bin placement, cube picking, USB insertion, and cube pushing. The [launcher](scripts/visual_audit/run_history_sac.sh) runs seeds 251, 257, 263, 269, and 271 for each task. Set `COVER_PYTHON` to override its Python executable.

```bash
./scripts/visual_audit/run_history_sac.sh results/local/history
python -m experiments.visual_audit.summarize_sara_history_ablation --root results/local/history
```

Use a separate output directory for each protocol. A completed seed is reusable with `--resume` when its configuration and source hash match. An interrupted seed starts again. Keep historical runs that excluded assisted episodes separate from the current study.

## Other entry points

| Study | Start here |
| --- | --- |
| Audit timing, ranking, and relabeling | [Paired online experiments](experiments/visual_audit/run_bidirectional_online.py) |
| Reward-source controls | [ResNet classifier](scripts/visual_audit/run_resnet.sh) and [visual reward controls](scripts/visual_audit/run_visual.sh) |
| Reusing demonstration anchors | [Demo anchor experiment](scripts/visual_audit/run_demo_anchors.sh) |
| Counterfactual progress estimates | [Gain queries](experiments/visual_audit/run_gain_query_online.py) and [localized queries](experiments/visual_audit/run_localized_gain_online.py) |
| Interactive MuJoCo and SpaceMouse | [USB simulator](scripts/run_hilserl_usb_sim.sh) and [UR7e simulator](scripts/run_ur7e_sim_test.sh) |
| UR7e HiL-SERL integration | [Setup and shadow-mode checks](experiments/real_ur7e/README.md) |
| Offline benchmarks | [RoboRewardBench](experiments/roborewardbench) and [simulation controls](experiments/benchmarks) |

For the paired audit study, `gated_autonomous_only` restricts query candidates to autonomous episodes. The older `*_with_interventions` names now alias the inclusive defaults. Use `gated_confirmed` to restrict post-prefix replay writes to directly confirmed episodes.

```bash
python -m experiments.visual_audit.run_bidirectional_online \
  --task usb_insertion --seeds 277 --cutoff-source demo_anchors \
  --arms error_risk_gated gated_confirmed gated_autonomous_only cf_gain_gated \
  --risk-threshold 0.35 --relabel-mode directional --out results/local/usb_insertion --resume
```
