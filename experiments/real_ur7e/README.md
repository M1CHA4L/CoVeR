# UR7e 抬木块上机流程

CoVeR 在独立 PyTorch 进程中给回合评分。原版 HIL-SERL 的 JAX Actor 和 Learner 通过本机 HTTP 读取评分和重标更新。真机首轮使用现有 HIL-SERL 策略和分类器进行影子验证。

## 1. 在目标机器检查依赖和档案

从仓库根目录设置以下路径。ROS 驱动、夹爪和相机按实验室现有 UR7e 流程配置。可信的示范 PKL、Flax 分类器和 CoVeR 权重保存在机器本地。

```bash
export HIL_SERL_ROOT=/path/to/hil-serl-main
export HILSERL_PYTHON=/path/to/hilserl/bin/python
export COVER_PYTHON=/path/to/gym_hil/bin/python
export COVER_MODEL_PATH=/path/to/Qwen3-VL-2B-Instruct
export DEMO_PATH=/path/to/cube_lift_demos.pkl
export BASELINE_CLASSIFIER_PATH=/path/to/classifier_ckpt
python3 experiments/real_ur7e/preflight.py --mode shadow
```

此检查读取文件并探测 JAX 运行时，全程与机械臂断开。检查结果为 `FAIL` 时，修正该项路径或运行环境。CoVeR 评分环境需要本地 Qwen、PyTorch、LeRobot TOPReward 和本包。Learner 使用项目现有的 `jax.sharding.PositionalSharding` 接口，应沿用原版 HIL-SERL 已验证的 JAX/Flax 组合。显存用 Actor、Learner 和 CoVeR 同时运行时的实测峰值记录。

在允许机械臂运动前，由现场操作者按设备和工位流程验证急停、防护停止和空间限制，再核对 SpaceMouse 方向、接管和复位。急停和防护停止属于机器人安全系统。 [Universal Robots e-Series 上机前检查](https://www.universal-robots.com/manuals/EN/HTML/SW10_14/Content/prod-serv-man/E-series/serv-man-pre-use-assessment.htm)

## 2. 离线校准初始阈值

用人工已经确认的成功示范生成分数。校准文件和后续评估回合应独立。默认的 `-0.30` 是通用启动值，实拍抬方块的分数范围更低。先看正负样本分数，再确认阈值与所用相机、指令及分辨率匹配。

```bash
mkdir -p runs/cube-lift-shadow
export COVER_LOG_DIR="$PWD/runs/cube-lift-shadow/cover"
export CHECKPOINT_PATH="$PWD/runs/cube-lift-shadow/learner"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

"$COVER_PYTHON" experiments/real_ur7e/audit_hilserl_demos.py \
  --demo-path "$DEMO_PATH" \
  --out-json runs/cube-lift-shadow/demo_scores.json
```

已有方法以已确认成功分数的最小值为初始切点。服务按严格大于阈值判定。可用 `np.nextafter(min_score, -np.inf)` 保留分数等于切点的示范；再用独立失败片段检查错奖。

## 3. 影子采集

先启动评分服务，使用已经检查过的 `VLM_THRESHOLD`。启动器默认把提前复位保留为待人工判断的事件。影子回合沿用原版分类器的奖励和终止条件。

```bash
./experiments/real_ur7e/run_cover_server.sh --vlm-threshold "$VLM_THRESHOLD"
```

分别在两个终端执行以下命令，两个终端使用同一组环境变量和路径。真机 Actor 只在现场操作者完成设备检查后启动。若从已有原版策略开始，给影子 Learner 指定单独的检查点目录并从该策略的检查点启动。

```bash
python3 experiments/real_ur7e/preflight.py --mode shadow --cover-health-url http://127.0.0.1:5055
./experiments/real_ur7e/run_ur7e_learner_cover.sh --debug --auto_resume --cover_shadow_mode
./experiments/real_ur7e/run_ur7e_actor_cover.sh --debug --auto_resume --cover_shadow_mode
```

按回合 ID 对齐机器人录像、`episodes.jsonl` 和 `events.jsonl`。保留独立人工真值，任务成功以结束时夹住方块且清楚离桌为准。覆盖夹空、方块仍在桌上和抓起后掉落。记录原版奖励、Qwen 首次判定、CoVeR 首次判定、核验时间和评分等待。影子模式下 CoVeR 的确认留在审计日志中，在线头与 Replay 重标关闭。需要测自校准时，用独立服务和同一批数据按时间顺序重放。

```bash
"$COVER_PYTHON" experiments/real_ur7e/confirm_cli.py --cover-url http://127.0.0.1:5055
"$COVER_PYTHON" -m cover.log_audit --help
```

Actor 日志报告 `score_s` 与 `error`。评分请求在末步同步发起，`COVER_TIMEOUT_S` 可设定客户端超时。先测有无服务故障时的复位行为和等待时间。在线主动模式中，当前超时分支给出零奖励并记录 `cover_error`，应单独统计这些轮次。

## 4. 主动奖励与回溯验证

用单独的 `COVER_LOG_DIR` 和 `CHECKPOINT_PATH` 运行主动试验，两个进程使用同一模式。启动前先由操作者确认回退流程，验证一次错奖可以凭回合 ID 撤销，且其终止标记和 Replay 中相邻回合的值保持一致。

主动试验先前置校准并注入可信锚点，按同一份示范、初始策略与复位条件对比原版奖励。分别记录新任务的准备时间、在线环境步数、错奖和漏判、人工核验用时，以及独立评估成功率。成功率用人工真值统计，初次下发的奖励与重标后的奖励分别汇报。

```bash
python3 experiments/real_ur7e/preflight.py --mode active --vlm-threshold "$VLM_THRESHOLD"
"$COVER_PYTHON" experiments/real_ur7e/audit_hilserl_demos.py \
  --demo-path "$DEMO_PATH" --seed-server-url http://127.0.0.1:5055 --label 1
```

离线接入验证可在机器人断开时运行。

```bash
PYTHONPATH="$PWD/src" "$COVER_PYTHON" -m unittest discover \
  -s tests -p 'test_real_ur7e_bridge.py' -v
```
