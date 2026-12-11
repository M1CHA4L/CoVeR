# CoVeR 论文修改、实验验证与问题记录

本文档集中记录 **CoVeR (Conformal Verification & Auditing) + HiL-SERL** 项目在解耦修复、多任务主表补齐、无硬截断自然收敛、防劣化守门头改造、纯 VLM 表征选型、次级消融与真实操作日志审计上的全部改动、实测数据、代码索引及待解决问题。所有数值均来自磁盘 JSON 汇总与实际运行日志，不含推测或未实测数据。

---

## 当前研究主张与投入核算（12 月 10 日）

CoVeR 研究机器人离策略强化学习中延迟到达的视觉奖励核验和回放修复。目标是复用已有任务演示，减少专门为奖励分类器采集的数据。当前实验分别记录策略在环境真值下的成功率、新发正奖中的实际失败比例，以及真实成功收到正奖的比例。

四组归因对照在两个任务上各用 6 个配对种子。每个任务和种子共用 15 条脚本化演示，5 条成功锚点来自这些演示。原始 VLM 使用 0 次额外确认，另外三组使用完全相同的 8 个模拟结果标签。真机演示、额外确认的操作分钟数与节省工时待实测。方法和复现命令见 [README](README.md)，逐种子记录和配对统计见 [归因实验](results/recovery_attribution/)。

四组对照均已完成，共 48 次恢复训练。按原始 VLM、仅改确认条目、简单线性全量重标、CoVeR 硬撤销的顺序，末十次评估的平均真实成功率在 USB 插入上为 **0.4%、0.0%、27.4%、72.8%**，在放箱上为 **13.3%、13.9%、16.3%、18.7%**。CoVeR 相对单个岭回归头在 USB 上 5 胜 1 负（双侧配对符号翻转检验 *p* = 0.0625），放箱上 3 胜 3 负（*p* = 0.8125）。放箱恢复期仍有 70/114 个正奖发给失败轨迹。USB 上已有的基础集成重标也达到 72.8%，本次差异衡量整套规则相对单个线性头的贡献。

## 1. 论文归位总览（正文主线 / 消融与附录 / Limitations）

| 论文位置 | 对应内容 | 核心结论 / 作用 |
|---|---|---|
| **Method + Main Setup** | `terminated` / `truncated` / `reward` 严格解耦 + 有限视界截断掩蔽（`bootstrap_on_trunc=False`） | 消除伪正奖耦合进 Bellman `done` 掩码及 `fast_head` 早停导致的隐式长度捷径；估计同一批确认下回溯修复相对只修未来的配对效应。 |
| **Method (VLM Guard)** | 闭式 LOO 不劣化门控（`do_no_harm_gate`）+ 解耦高置信 `0→1` 恢复（`gate_allows_restore`）+ 负例邻近抹零（`neg_proximity_revoke`）+ 残差先验对比 | 解决“当原 VLM 本身较强时，小样本视觉头反而越改越差”的退化风险；在合成强 VLM（`96%`）下实现 `0/13` 劣于 VLM。 |
| **Main Table 1 & Analysis** | 5 场景 × 10 种子统一常率预算主表（`q ≤ 20`）+ 口径 3 无硬截断自然收敛 Pareto（5 场景 × 5 种子） | 验证常数预算双预算控制把均成功从 `66.0%` 提到 `74.0%`；无硬截断自然收敛时，`ood_ppl_fused_th025` 将询问率压至 `30.3%`（在线部分低至 `8.6%`）且总体错奖 `rFP=1.32`。 |
| **Representation Study** | 纯 `Qwen3-VL` 表征 vs. 独立 `DINOv2-Small` 编码器对比 | 部署上可只保留单一 VLM，在 `B=16` 下总体精度更高（`0.948` vs. `0.929`），但需诚实汇报 `B=8`、几何近失误与冷启动 OOD 检错 AUROC 略弱于独立视觉编码器。 |
| **Ablations & Boundary** | `place_in_bin` 适用边界 + `K` 扫描 + `6+0` vs `2+4` + `flip_select` + USB 2×2 倒序传播 | 明确方法边界：`place_in_bin` 等高稀疏/长尾视觉方差任务不能仅靠排序调参解决，须保住真成功召回与安全恢复。 |
| **Limitations & Future Work** | 真实操作日志覆盖率/延迟/遗漏尚未实测（附已就绪的审计工具）；闭环守门头已在两个任务上评估，真实日志和部署风险仍待验证 | 坦诚汇报无弹窗方案依赖真实人工介入覆盖率；给出 [src/cover/log_audit.py](src/cover/log_audit.py) 与 [audit_operator_logs.py](experiments/passive_feedback/audit_operator_logs.py) 供真机日志接入即测。 |

---

## 2. 修改一：环境终止、时间截断与奖励严格解耦 + 有限视界自举掩蔽

### 2.1 旧协议问题诊断
1. 旧训练脚本（如 [study_reverse_propagation.py](experiments/usb_insertion/study_reverse_propagation.py) 与 [run_place_in_bin_k_sweep.py](experiments/ranking_ablation/run_place_in_bin_k_sweep.py)）使用 `done = bool(last and raw_rew >= 1); trunc = bool(last and not done)`，将预测奖励直接写进 Bellman 终止掩码 `done`。
2. `ConformalPurifier.purify_replay`（[src/cover/conformal_purify.py](src/cover/conformal_purify.py)）只改 `replay.rewards[end_idx]` 而不改 `replay.dones`，导致原本被伪正奖污染的轨迹即便奖励被抹零，仍带着旧的 `done=True` 阻断后续自举；而 `fast_head` 早停又会因成功轨迹更短而泄露长度捷径。

### 2.2 修复设计与有限视界自举发现
- **独立记录**：在 [src/cover/transitions.py](src/cover/transitions.py) 实现 `record_decoupled_episode`、`assert_done_trunc_unchanged` 与 `summarize_replay_decoupling`。[run_decoupled_core_control.py](experiments/core_recovery/run_decoupled_core_control.py) 使用统一 `termination_mode="env_horizon"`（`H = 25`），`PandaUSBInsertionEnv` 与 `PandaPlaceInBinTaskEnv` 内部均不触发终止，故全程物理上 `terminated = False`、`truncated = (t == 25)`，奖励写入/重标完全不改变 `dones` 与 `truncateds`。
- **有限视界自举漂移与修复**：由于状态观测 [obs_vec_from_step](src/cover/envs/tabletop_envs.py) 显式包含归一化时间步 `step / horizon`，当 `bootstrap_on_trunc=True` 且所有 demo 与探索回合均 `done=0, trunc=1` 时，`MultiStepSAC`（`src/cover/rl_sac.py`）在无任何吸收态边界的 MDP 上自举，导致 1-seed 冒烟中 Q 值逼近无限视界几何上界 `1/(1-γ)`：
  - `usb_insertion`（seed 29, `γ=0.96`）：Phase-1 结束 `max|Q|=11.074`，Phase-2 升至 **`23.041`**；
  - `place_in_bin`（seed 19, `γ=0.97`）：Phase-1 结束 `max|Q|=7.173`，Phase-2 升至 **`21.395`**。
- 因此在 [src/cover/rl_sac.py](src/cover/rl_sac.py) 中新增向后兼容选项 `bootstrap_on_trunc: bool = True`，在 `--no-bootstrap-on-trunc` 时按时间索引有限视界终止规则对 `clamp(done + truncated, max=1.0)` 掩蔽自举（Pardo et al., ICML 2018），`max|Q|` 随即稳定回归 `[0, 1.2]` 区间（未修改任何旧实验默认参数）。

### 2.3 10 种子配对核心对照结果（`env_horizon`, `bootstrap_on_trunc=False`, `K=8` 全 Phase-1 均匀随机确认）
数据来源：[results/decoupled_core_control/summary.json](results/decoupled_core_control/summary.json)，汇总图：[decoupled_core_control.png](results/decoupled_core_control/decoupled_core_control.png)。

| 任务 (`n=10`) | 组别 | `pre` | `last10` | `final` | `AUC` | `first8` | `stable8 (3x)` | `stable7 (3x)` | `post_f8_hold` | `rFP (P1+P2)` | `newFP` / `newFN` | `newTPR` | `max\|Q\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`usb_insertion`** | `future_only` | `1.1%` | `3.6%` | `0.0%` | `2.2%` | `0/10` | `0/10` | `0/10` | `-` | `24.0 (23.9+0.1)` | `0.1 / 0.4` | `65.6%` | `1.170` |
| **`usb_insertion`** | `relabel_uniform` | `1.1%` | **`53.4%`** | **`56.7%`** | **`23.5%`** | **`10/10`** | **`8/10`** | `8/10` | `48.0%` (`s8: 61.2%`) | **`0.3 (0.0+0.3)`** | `0.3 / 1.2` | `83.7%` | `1.120` |
| **`place_in_bin`** | `future_only` | `3.3%` | `17.0%` | `13.3%` | `13.5%` | `4/10` | `1/10` | `1/10` | `31.0%` (`n=4`) | `12.7 (11.1+1.6)` | `1.6 / 7.1` | `11.1%` | `1.191` |
| **`place_in_bin`** | `relabel_uniform` | `3.3%` | `32.2%` | `27.8%` | `14.1%` | `5/10` | `0/10` | `1/10` | `20.7%` (`n=5`) | **`2.5 (0.1+2.4)`** | `2.4 / 7.1` | `21.7%` | `1.142` |

- **解耦校验不变量**：两任务两臂共计 80 条回放轨迹均值均严格满足 `done=0.0, truncated=80.0`，`both_done_and_trunc_max=0`、`neither_done_nor_trunc_max=0`、`fp_with_done_max=0`，`purify_replay` 后 `dones/truncateds` 零改动。
- **配对显著性（`relabel_uniform - future_only`，双侧精确符号翻转检验）**：
  - `usb_insertion`：`last10` **`+49.9 pp`**（`10W/0T/0L, p=0.00195`）、`final` **`+56.7 pp`**（`7W/3T/0L, p=0.0156`）、`AUC` **`+21.3 pp`**（`p=0.00195`）、`final_replay_fp` **`-23.7`**（`p=0.00195`）。
  - `place_in_bin`：`final_replay_fp` **`-10.2`**（`p=0.00195`）、`last10` `+15.2 pp`（`7W/0T/3L, p=0.0254`），但 `final`（`+14.4 pp, p=0.406`）与 `AUC`（`+0.6 pp, p=0.914`）未能稳定恢复——清楚定义了单靠历史清洗均匀采样的**适用边界**：在 `place_in_bin` 上不仅 Phase-2 真成功召回仅 `21.7%`（`new_issued_fn=7.1`，历史真成功保留率仅 `37.5%` on `n_valid=4`），且冻结头在个别分布外种子（`seed 41` `newFP=7`、`seed 47` `newFP=11`）仍漏出大量新错奖并崩溃至 `0/9`。
- **与旧耦合口径（5 种子 `[29,31,37,41,43]`）交叉对比**：在旧耦合协议 [results/reverse_prop_factorial/joint/summary.json](results/reverse_prop_factorial/joint/summary.json)（`done = raw_rew>=1`, Phase-2 `fast_head` 早停, 仅从 `raw_rew==1` 选 `K=8`）下，`future_only` `last10=3.32/9, final=6.2/9, s8=2/5, rFP=26.0`、`relabel_uniform` `8.62/9, final=9.0/9, s8=5/5, rFP=4.2`；在严格解耦 `env_horizon` 5 种子同子集下分别为 `future_only` `0.32/9 (3.6%), final=0.0%, s8=0/5, rFP=24.0` 与 `relabel_uniform` `4.64/9 (51.6%), final=55.6%, s8=4/5, rFP=0.0`。严格解耦剔除 `done` 与早停泄漏后，回溯净化的净增益依然巨大，但固定 25 步下的末段持稳率从虚高表面回到 `~48%–61%`。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MUJOCO_GL=egl \
  /home/michael/miniconda3/envs/gym_hil/bin/python \
  /home/michael/CoVeR/experiments/core_recovery/run_decoupled_core_control.py \
  --output /home/michael/CoVeR/results/decoupled_core_control \
  --tasks usb_insertion place_in_bin --termination-mode env_horizon --no-bootstrap-on-trunc --resume
```

---

## 3. 修改二：多任务闭环主表补齐（`q ≤ 20`）与口径 3 无硬截断自然收敛

1. **5 场景 × 10 种子统一上限主表（[results/multitask_main_5x10/sim_ppl_summary.json](results/multitask_main_5x10/sim_ppl_summary.json)）**：
   - 使用固定参考目标查询率 `B / T`（`target_rate`）的乘性对偶门控 + 历史复核共享上限 `q ≤ 20`，在全部 5 场景 × 10 种子（`n=50`）上：
     - `oracle`：`task=78.2%`、`judge=100.0%`；
     - `raw_vlm`：`task=56.4%`、`judge=20.3%`、`issFP=62.7`、`rFP=62.7`、`tp_recall=96.2%`；
     - `cover_v3 (q=20.0)`：`task=66.0%`、`judge=83.9%`、`issFP=7.9`、`rFP=7.1`、`FN=4.9`、`tp_recall=59.3%`；
     - `ood_ppl_fused_dyn_budget (q=20.0)`：**`task=74.0%`**、`judge=84.2%`、`auto_acc=79.9%`、`issFP=9.4`、**`rFP=5.2`**、`FN=2.7`、**`tp_recall=73.4%`**（在线 `16.6` 次 + 历史 `3.4` 次，末次询问推迟至 `last_query_ep=65.5`）。其中 `usb_insertion=86.7% (tp_recall=100%)`、`pick_cube=87.8%`、`push_cube=75.6%`、`place_in_bin=40.0%`、`stack_cube=80.0%`。
   - **已放弃方案（负结果）**：`OODPerplexityGate` 曾尝试 `receding_rate = (B - q) / (T - ep)`，导致中期收紧门限（`place_in_bin` `issFP` 从 `9.4` 升至 `13.8`）并在末期 `r_eff → 1.0` 时突刺耗尽预算（`8/10` 次在 `ep=65` 烧光最后额度），3×5 均成功率从 `78.5%` 暴跌至 `62.2%`。已彻底回滚，[src/cover/ood_ppl.py](src/cover/ood_ppl.py) 保持常数 `target_rate`。
2. **口径 3：统一 `early_stop="oracle"` + 无硬截断自然收敛 Pareto（5 场景 × 5 种子，[results/unified_oracle_uncapped/summary.json](results/unified_oracle_uncapped/summary.json)）**：
   - 统一终止规则后，`raw_vlm` 在 `stack_cube` 上的长度捷径消失（由 `96.7%` 跌回 `55.6%`），5 场景均值：`oracle=85.8%` vs. `raw_vlm=47.1% (rFP=53.4)`。
   - **`ood_ppl_fused_th025`**：仅用 `23.1` 次平均询问（`qRate=30.3%`）达到 `task=76.0%`、`judge=95.5%`、`auto_acc=94.0%`、`rFP=1.32`、`tp_recall=96.4%`、`FN=0.32`；在线询问率随训练自然衰减 `[56.7%, 24.9%, 16.4%, 8.5%, 8.6%]`（对比 `cover_v3_free` 需 `42.9` 次 `qRate=55.6%`，末段仍 `35.5%`；`ood_ppl_nofuse_th045` 需 `64.8` 次 `83.2%`，虽 `task=78.2%` 但全周期依赖人工）。

---

## 4. 修改三：防止验证器弱于原 VLM 的改造（核心方法升级）

### 4.1 机制设计（[online_head_verify.py](src/cover/online_head_verify.py) & [conformal_purify.py](src/cover/conformal_purify.py)）
1. **VLM 残差先验（`vlm_prior_from_score`）**：将校准后 VLM margin `m = s - τ`（或 `z_diff - z_τ`）经 `tanh(m / scale)` 映射到 `(-1, 1)`，仅作可开关分支供残差学习：`targets = (2y - 1) - w_p · prior`，预测 `scores = w_p · prior + α^T k(x)`；在 `kernel="rbf"` 时采用中位数距离自适应带宽平稳 RBF 核，不加 `+1` 常数偏置。
2. **闭式加权岭回归 LOO 不劣化门控（`do_no_harm_gate`）**：利用每次 `_fit()` 求解的 `A_j^{-1} = (K + diag(λ_j / w_j))^{-1}`，直接用闭式留一法恒等式算出零开销精确 LOO 预测（已验证与暴力重训误差 `< 1e-9`）：
   $$\hat{y}_{j,-i}^{\text{LOO}} = y_i - \frac{\alpha_{j,i}}{(A_j^{-1})_{ii}}, \qquad y_i \in \{-1, +1\}$$
   仅统计**非锚点人工审计样本**（`is_audited=True`, `n_audited ≥ 6`, `n_neg ≥ 2`）：只有当 **VLM 审计错误率 `> 5%`** 且 **头部的 LOO 准确率严格优于 VLM**（或准确率持平且 LOO Brier 严格更低）时才开闸改判；否则无条件透传原 VLM（`gate_passthrough_vlm`）。
3. **负例邻近才硬抹零（`neg_proximity_revoke`）**：取消对未见正例的盲目 OOD 抹零——仅当 `vlm_pos=1` 样本落在**最近确认负例比正例更近且距该负例 `≤ P90 × 1.15` 自适应邻域**内（或处于已知流形内侧且 `mean ≤ 0`）时才硬抹为 `0.0`；纯未知 OOD `vlm_pos=1` 保留为 `1.0` 并按 `exp(-κ(σ + ν)) ∈ [0.15, 0.75]` 下调 Bellman 权重 `td_weight`。
4. **解耦门控恢复（`gate_allows_restore`）**：在首次严格禁止 `0 → 1` 的消融（[results/guarded_residual_ablation/summary.json](results/guarded_residual_ablation/summary.json)）中暴露出 `allow_restore=False` 把召回天花板卡死在 VLM 假阴性上（如 `berkeley_fanuc_box` VLM 仅 `0.250`、`stanford_hydra_toast` 仅 `0.500`）。因此新增 `gate_allows_restore`：回放清洗阶段仍保持保守 `allow_restore=False`，测试/门控已开闸阶段允许对置信为正样本执行 `0 → 1` 恢复（`gated_restore_pos`），门控未开闸时仍严格透传 VLM。

### 4.2 离线 RoboRewardBench 13 真实任务（679 视频 × 10 种子）完整对比
数据来源：[guarded_residual_restore_ablation/summary.json](results/guarded_residual_restore_ablation/summary.json) 与 [guarded_residual_restore_ablation.png](results/guarded_residual_restore_ablation/guarded_residual_restore_ablation.png)（对比图）。

#### 表 A：`qwen_vl` 表征总体聚合（`B=8` 与 `B=16`）
| Arm | 配置要点 (`resid`, `gate`, `restore`, `negProx`) | `B=8` `hAcc`/`hF1`/`hRec` | `B=8` `hFP`/`hNM` | `B=8` `gate` / 劣于VLM `(A/F/R)` | `B=16` `hAcc`/`hF1`/`hRec` | `B=16` `issFP`/`repFP`/`hFP`/`hNM` | `B=16` `gate` / 劣于VLM `(A/F/R)` |
|---|---|---|---|---:|---|---:|---:|
| `raw_vlm` | 原 VLM | `0.620 / 0.562 / 0.740` | `5.1 / 1.62` | `0%` / `0/0/0` | `0.620 / 0.562 / 0.740` | `11.6 / 11.6 / 5.1 / 1.62` | `0%` / `0/0/0` |
| `cover_v3_linear` | 无门控（旧版） | **`0.889 / 0.847 / 0.886`** | `1.1 / 0.54` | `100%` / `0/0/4` | **`0.948 / 0.917 / 0.920`** | `0.8 / 0.6 / 0.4 / 0.22` | `100%` / `0/0/3` |
| `cover_v3_rbf` | RBF 无门控 | `0.882 / 0.837 / 0.879` | `1.2 / 0.55` | `100%` / `1/1/4` | `0.935 / 0.901 / 0.912` | `0.7 / 0.4 / 0.6 / 0.39` | `100%` / `0/0/2` |
| `gate_linear` | `(0, ✔, ✔, ✘)` | `0.877 / 0.836 / 0.875` | `1.3 / 0.62` | `65%` / `0/0/3` | `0.921 / 0.891 / 0.906` | `1.2 / 0.7 / 0.7 / 0.45` | `76%` / `0/0/2` |
| `gate_rbf` | `(0, ✔, ✔, ✘)` RBF | `0.880 / 0.839 / 0.885` | `1.3 / 0.65` | `70%` / `0/1/5` | `0.933 / 0.901 / 0.919` | `1.2 / 0.5 / 0.6 / 0.43` | `83%` / `0/0/2` |
| `resid_gate_linear_norest` | `(1, ✔, ✘, ✘)` | `0.821 / 0.695 / 0.689` | `1.3 / 0.66` | `73%` / `0/0/5` | `0.881 / 0.769 / 0.709` | `1.2 / 0.6 / 0.4 / 0.22` | `85%` / `0/0/2` |
| `resid_gate_linear` | `(1, ✔, ✔, ✘)` | `0.858 / 0.767 / 0.785` | `1.3 / 0.66` | `73%` / `0/0/5` | `0.928 / 0.857 / 0.833` | `1.2 / 0.6 / 0.4 / 0.22` | `85%` / `0/0/2` |
| `resid_gate_rbf` | `(1, ✔, ✔, ✘)` RBF | `0.864 / 0.800 / 0.858` | `1.6 / 0.75` | `73%` / `0/0/3` | `0.932 / 0.870 / 0.868` | `1.8 / 0.7 / 0.5 / 0.33` | `84%` / `0/0/3` |
| `gate_negprox_linear` | `(0, ✔, ✔, ✔)` | `0.867 / 0.831 / **0.904**` | `1.6 / 0.74` | `65%` / **`0/0/2`** | `0.923 / 0.893 / 0.919` | `1.3 / 0.6 / 0.8 / 0.51` | `78%` / **`0/0/1`** |
| `full_linear` | `(1, ✔, ✔, ✔)` | `0.832 / 0.747 / 0.809` | `1.8 / 0.72` | `74%` / `0/0/2` | `0.903 / 0.826 / 0.840` | `1.3 / 0.6 / 0.9 / 0.37` | `85%` / `0/0/2` |
| `full_rbf` | `(1, ✔, ✔, ✔)` RBF | `0.846 / 0.779 / 0.868` | `1.9 / 0.72` | `76%` / `0/0/2` | `0.912 / 0.853 / 0.874` | `2.0 / 0.6 / 0.8 / 0.31` | `85%` / **`0/0/1`** |

- `dinov2 B=16` 参考：`gate_linear` **`hAcc=0.935, hF1=0.904, hRec=0.875`**（`below=0/0/3`），略超无门控 `cover_v3_linear`（`0.929 / 0.897 / 0.869`, `0/1/3`）；`gate_negprox_linear` `0.918 / 0.895 / 0.897`；`resid_gate_rbf` `0.912 / 0.864 / 0.831`；`resid_gate_linear_norest` `0.855 / 0.736 / 0.644`。

#### 表 B：关键真实任务分解（`qwen_vl B=16`）
| 任务 | `raw_vlm` (`Acc/Rec`) | `cover_v3_linear` | `resid_gate_linear_norest` | `gate_linear` | `gate_negprox_linear` | `full_rbf` |
|---|---|---|---|---|---|---|
| `berkeley_fanuc_box` (VLM 多漏报) | `0.556 / 0.250` | `1.000 / 1.000` | `0.633 / 0.250` | **`1.000 / 1.000`** | **`1.000 / 1.000`** | `0.889 / 1.000` |
| `stanford_hydra_toast` (VLM 漏+误) | `0.476 / 0.500` | `1.000 / 1.000` | `0.938 / 0.500` | **`1.000 / 1.000`** | **`1.000 / 1.000`** | `0.952 / 0.500` |
| `roboturk_laundry` (掉 Recall) | `0.294 / 1.000` (`F1=.455`) | `0.729 / 0.600` (`F1=.559`) | `0.782 / 0.640` (`F1=.635`) | `0.641 / 0.700` | `0.700 / 0.760` (`F1=.603`) | **`0.747 / 0.800` (`F1=.659`)** |
| `cmu_pickup_yellow` | `0.625 / 1.000` (`F1=.769`) | `0.988 / 0.980` | `0.988 / 1.000` | `0.975 / 0.960` | **`1.000 / 1.000`** | `0.875 / 1.000` |
| `cmu_play_radish` (原 VLM 满分) | `1.000 / 1.000` | `1.000 / 1.000` | `1.000` (`gate=0%`) | `1.000` (`gate=0%`) | `1.000` (`gate=0%`) | `1.000` (`gate=0%`) |
| `utokyo_pr2_bread` (强 VLM 0 误报) | `0.800 / 0.600` | `0.800 / 0.600` | `0.800` (`gate=0%`) | `0.800` (`gate=0%`) | `0.800` (`gate=0%`) | `0.800` (`gate=0%`) |

#### 表 C：合成 VLM 强度压力测试（真实 `qwen_vl` 视频特征 `B=16`，**合成随机对称翻转 VLM 分数**）
| 合成 VLM 准确率 | `raw_vlm` `hAcc` | `cover_v3_linear` `hAcc` (`below`, 最差差值) | `gate_linear` (`gate`, `below`, 最差) | `resid_gate_linear` (`gate`, `below`, 最差) | `gate_negprox_linear` (`gate`, `below`, 最差) | `full_rbf` (`gate`, `below`, 最差) |
|---|---:|---:|---:|---:|---:|---:|
| `60%` | `0.591` | **`0.937`** (`0/13, +0.167`) | **`0.926`** (`91%, 0/13, +0.129`) | `0.783` (`91%, 0/13, +0.033`) | `0.918` (`92%, 0/13, +0.153`) | `0.766` (`91%, 0/13, +0.033`) |
| `80%` | `0.788` | **`0.926`** (`1/13, -0.141`) | `0.905` (`69%, 1/13, -0.041`) | `0.857` (`84%, 1/13, -0.012`) | `0.903` (`68%, 1/13, -0.029`) | `0.845` (`82%, 0/13, +0.000`) |
| `90%` | `0.894` | `0.920` (`4/13, -0.247`) | **`0.939`** (`55%, 1/13, -0.041`) | `0.917` (`67%, 1/13, -0.018`) | `0.934` (`55%, 1/13, -0.041`) | `0.915` (`65%, 1/13, -0.006`) |
| `96%` | `0.952` | `0.933` (`5/13, -0.218`) | **`0.959`** (`25%, 0/13, +0.000`) | **`0.959`** (`35%, 0/13, +0.000`) | `0.958` (`25%, 1/13, -0.016`) | `0.956` (`37%, 0/13, +0.000`) |

- **方法洞察**：**`gate_linear` / `gate_negprox_linear`（LOO 门控 + 解耦恢复，不把嘈杂 VLM 先验硬加回测试预测）显著优于“无门控旧头”和“强加 `residual_prior_weight=1.0`”**：当 VLM 弱（`60%`）时避免把错的 `-prior` 注入预测导致跌至 `0.783`，而是直接升至 `0.926`；当 VLM 强（`90%–96%`）时超越两者（`0.939`、`0.959`）且把旧版 `-0.247 / -0.218` 的崩溃消除至 `+0.000`。

```bash
/home/michael/miniconda3/envs/gym_hil/bin/python \
  /home/michael/CoVeR/experiments/roborewardbench/eval_guarded_residual_all13.py \
  --mode decoupled_restore --output /home/michael/CoVeR/results/guarded_residual_restore_ablation
```

---

## 5. 修改四：表征选型权衡（纯 `Qwen3-VL` vs. 独立 `DINOv2-Small`）

1. **纯 VLM 单模型优势**：去掉了推理时第二视觉骨干 `DINOv2-Small` 的依赖与显存开销；在无步级早停的回合末设定下可与 VLM 评分共享一次前向。在 `B=16` 时 `qwen_vl` 的总体精度高于 `dinov2`（[all13_summary.json](results/roborewardbench_all13/all13_summary.json)：`0.948` vs. `0.929`；无上限 `cover_v3_uncapped`：`0.959` vs. `0.935`）。
2. **明确代价与实现细节**：
   - `B=8` 下 `qwen_vl` 略低于 `dinov2`（`0.889 / 0.847` vs. `0.900 / 0.863`），且几何近失误误报 `hNM` 在两种预算下均更高（`B=16`: `0.22` vs. `0.15`；`B=8`: `0.54` vs. `0.35`）。
   - 冷启动 609 条真实视频 OOD 检错 AUROC 较低（[offline_all13_summary.json](results/ppl_ablation/offline_all13_summary.json)：阳性内抓 FP `0.760` vs. `0.805`；全样本 `0.534` vs. `0.584`）。
   - 当前 [usb_perception.py](src/cover/usb_perception.py) 中 `pool_qwen_visual` 仅抓取了 `visual.pooler_output` 的**末帧 2×2 空间池化**（纯视觉投影特征，且 `score_and_feature()` 默认写死 USB 指令未参数化 `instruction`），尚**未**提取 LLM 倒数层包含语言指令与时序上下文的 hidden state。

---

## 6. 修改五：次级消融与负结果记录（不作为主方法调参依据）

1. **`place_in_bin` 确认预算与排序消融（10 种子，旧耦合口径）**：
   - `K=0/1/2/6`（[place_in_bin_k_sweep/summary.json](results/place_in_bin_k_sweep/summary.json)）：`k2_visual_novelty` `last3=55.9%, s7=6/10, s8=5/10, rFP=0.4, hist_tp_ret=15.3%, newTPR=41.9%`；反而是 `k6_visual_novelty` 降至 `last3=38.1%, s7=4/10, rFP=4.3`，表明单纯在历史 `raw_rew==1` 上加视觉新颖度并不单调提升。
   - `6+0` vs `2+4`（[place_in_bin_phase2_split/summary.json](results/place_in_bin_phase2_split/summary.json)）与 `flip_select`（[place_in_bin_flip_select/summary.json](results/place_in_bin_flip_select/summary.json)）：`b2_4_pos_first` `last3=37.0%, rFP=0.8`；`b2_4_fn_first` 在保留/恢复真成功下升至 `last3=45.6%, s7=6/10` 但带来 `newFP=5.5, rFP=3.9`；固定样本先看是否可能改判、再保真成功的排序仅作次级观察。
2. **USB 25 步倒序传播 2×2 控制对照（5 种子，旧耦合口径）**：
   - `joint` 模式（[reverse_prop_factorial/joint/summary.json](results/reverse_prop_factorial/joint/summary.json)）：`relabel_priority_fresh` `s8=5/5, mean_u=1016 (7.3s), last10=9.00/9, post8=82.4%`，`relabel_reverse_fresh` `s8=5/5, mean_u=1208 (8.7s), last10=8.12/9`。
   - `matched_critic_only` 模式（[reverse_prop_factorial/matched_critic_only/summary.json](results/reverse_prop_factorial/matched_critic_only/summary.json)）：`relabel_uniform` `s8=5/5, mean_u=1240, last10=8.98/9, post8=85.3%`；`relabel_reverse_fresh` `s8=5/5, mean_u=1200 (8.5s), last10=8.64/9, post8=81.5%`。
3. **光照/反光扰动方向已取消**：所有新仿真实验严格保持中性标准光照。

---

## 7. 修改六：无弹窗反馈来源核查与真实操作日志审计工具

1. **真实日志缺失核查（诚实披露）**：经只读扫描 `/home/michael/CoVeR` 与 `/home/michael/gym-hil`，磁盘中**不存在真实机器人/人类操作事件日志**（仅含此前仿真训练 stdout 日志，及离线数据集元数据 `/home/michael/gym-hil/.cache/roborewardbench-all13/manifest.json`，无时间戳、人工介入或重启事件流）。[src/cover/passive_log.py](src/cover/passive_log.py) 仅为合成流生成器，严禁将其数据当作真实日志汇报。
2. **已就绪的真实日志审计工具**：新增纯标准库模块 [src/cover/log_audit.py](src/cover/log_audit.py) 与命令行工具 [experiments/passive_feedback/audit_operator_logs.py](experiments/passive_feedback/audit_operator_logs.py)（支持单表 `--input` 或 `--episodes` + `--events` JSONL/CSV，支持列名映射与 `--horizon-episodes / --horizon-seconds`）。核心输出包括：一致显式覆盖率（全体 / 按 `event_type` / 按 `vlm_reward` / 按真值，重点统计 VLM FP 检出率、错标率、遗漏率）、最早非负延迟分布（回合差与秒差各自的 `mean / median / p90 / max / zero_delay_rate` 及超视界统计）、以及遗漏与质量异常（未标注、仅模糊、同回合标签冲突、重复事件、负延迟异常、与真值不一致）。

```bash
/home/michael/miniconda3/envs/gym_hil/bin/python \
  /home/michael/CoVeR/experiments/passive_feedback/audit_operator_logs.py \
  --input /path/to/real_operator_logs.jsonl --horizon-episodes 5 --horizon-seconds 60 \
  --output /home/michael/CoVeR/results/passive_feedback/real_log_audit.json
```

---

## 8. 修改七：审稿人质疑专项消融与纯 Qwen3-VL 单模型解耦闭环验证

针对上一轮总结的 6 项审稿人质疑，本轮对第 1、2、3、5、6 项逐一完成代码升级与盘面实验闭环；第 4 项（真实操作日志）仍受限于磁盘无真实日志而保持阻塞待接入状态。

### 8.1 纯单模型 `Qwen3-VL-2B` 表征对比（`visual` vs. `llm_hidden` vs. `visual_llm`）

1. **特征抽取与单次前向对齐校验**：[src/cover/usb_perception.py](src/cover/usb_perception.py) 新增 `instruction` 参数化、`pool_qwen_single_view`、`combine_qwen_features`（单位 L2 均衡拼接），并在 `model.model.model.language_model.norm` 注册轻量 hook 仅切片 token `-2` 解码器隐状态（零额外全序列显存开销）。[extract_qwen_llm_hidden_all13.py](experiments/roborewardbench/extract_qwen_llm_hidden_all13.py) 在 679 条 `RoboRewardBench` 视频上导出 [qwen_llm_hidden_all13.npz](results/vlm_rigor_ablation/qwen_llm_hidden_all13.npz)（`2.53 MB`，耗时 `119.6s`）：样本 0 `lm_head` 投影与直出 logit 最大绝对误差 `0.031250`，视觉池化余弦相似度 `1.000000`，全 679 条得分与历史缓存最大偏差 `0.000000`。
2. **表征对比与理性改选**：基于 [results/vlm_rigor_ablation/summary.json](results/vlm_rigor_ablation/summary.json)（[vlm_rigor_ablation.png](results/vlm_rigor_ablation/vlm_rigor_ablation.png) Panel A）：
   - **609 条非锚点真实视频冷启动 OOD-PPL 检错 AUROC**（与裸 `ppl_bin` `all_err=0.4740, pos_fp=0.5856` 对比）：
     - `dinov2 (d=1920)`：`pos_fp_ood_ppl=0.8048, all_err_ood_ppl=0.5840, pos_fp_dnorm=0.8404`
     - `qwen_visual (d=8192)`：`pos_fp_ood_ppl=0.7596, all_err_ood_ppl=0.5335, pos_fp_dnorm=0.8502`（纯视觉新颖度 `pos_fp_dnorm` 略高于 `dinov2`）
     - `qwen_llm_hidden (d=2048)`：`pos_fp_ood_ppl=0.6022, all_err_ood_ppl=0.4583, pos_fp_dnorm=0.6835`
     - `qwen_visual_llm (d=10240)`：`pos_fp_ood_ppl=0.7289, all_err_ood_ppl=0.5165, pos_fp_dnorm=0.8490`
   - **13 任务 × 10 种子离线回放**：`qwen_llm_hidden` 单独使用出现严重判别退化（`B=16 cover_v3_linear` `hAcc=0.779, hF1=0.416, hRec=0.392`），原因是解码器末层高度对齐标量 YES/NO logit 方向（`y_pm1` 二值边界信息在预投影线性头部坍缩）。尽管预设 `B=16 gate_ipw_loo_linear` 自动选择器以 `0.781` 微弱领先选出 `qwen_visual_llm`（`qwen_visual` `0.775`），我们在 Step 5 闭环阶段**显式推翻该自动选择、改用纯 `qwen_visual`** 并在下文记录理由：`qwen_visual` 在闭环同预算 `B=8` 下全面占优（`cover_v3 0.847` vs. `0.831`、`gate_linear 0.836` vs. `0.821`、`gate_ipw_loo 0.738` vs. `0.710`），冷启动 `pos_fp` OOD AUROC 更高（`0.7596` vs. `0.7289`），合成 `r4` 近失误 FP 率更低，且 `B=16 gate_ipw_loo_negprox_linear` 持平（`0.921/0.888` vs. `0.924/0.889`）。

### 8.2 逆倾向加权（IPW）LOO 门控与 Strict-LOO Conformal 校准隔离消融

1. **核心接口**：[verify.py](src/cover/verify.py)、[online_head_verify.py](src/cover/online_head_verify.py) 与 [conformal_purify.py](src/cover/conformal_purify.py) 新增完全向后兼容的 `audit_prob` 透传、基于 `gate_use_ipw=True` 的自归一化 Hájek 加权门控及 Kish 有效样本量 `ess >= gate_min_audited` 检查、以及基于严格样本外 `loo_means - lcb_beta * loo_stds` 的 `conformal_mode="loo"`。
2. **隔离消融结论（[vlm_rigor_ablation/summary.json](results/vlm_rigor_ablation/summary.json) `exp_b_ipw_loo_isolation`，Panel B，注：图中 Panel B–D 展示 `qwen_visual_llm`，下表同步给出 `qwen_visual`）**：
   - **IPW + ESS 的偏差-方差权衡**：在 `B=16` 下，开启 IPW（`gate_ipw_linear`）稳健维持门控开闸率与泛化性能（`qwen_visual`: `gate=76%, ess=10.3, hAcc=0.921, hF1=0.891, below=0/0/2`；`qwen_visual_llm`: `gate=77%, ess=11.3, hAcc=0.931, hF1=0.893`）；在 `B=8` 极低预算下，严格要求 `ess >= 6` 会令部分分组被 ESS 拦截，主动采样方差上升（`qwen_visual`: `gate 65%->48%, ess=5.6, hF1 0.836->0.771, issFP 2.8->3.8`）。同时需诚实说明：在线流式 `propose` 中低确定性边界概率具有**近似正性**，而解耦 Phase-1 随机延迟确认则具有**精确已知倾向度** `8/25 = 0.32`（`ess = 8.00`）。
   - **LOO Conformal 消除 `q_conf=0` 退化，但与“盲目硬抹零”冲突**：`qwen_visual (B=16)` 下将 `conformal_mode` 从 `"insample"` 切换为 `"loo"` 后，`q_conf` 非零率由 `15% (mean=0.023)` 提升至 `72–75% (0.204–0.218)`；然而，若不配合负例邻近判定，较高样本外阈值与 LCB 悲观罚项叠加会过度撤销不确定真成功（`gate_ipw_linear 0.891` -> `gate_ipw_loo_linear 0.775`, `hRec 0.906 -> 0.753`），触发预设再规划阈值（`> 0.08` F1 下降）。引入 `neg_proximity_revoke=True` 后（`gate_ipw_loo_negprox_linear`），`qwen_visual (B=16)` 恢复至 `hAcc=0.921, hF1=0.888, hRec=0.911, repFP=0.6, below=0/0/1`（`qwen_visual_llm`: `0.924/0.889/0.907`），保留非退化样本外阈值 `q_conf=0.218 / 0.170`（同时承认：类别平衡权重与自适应采样下的 LOO 分位数属近似 Jackknife+ 校准而非精确有限样本无条件覆盖）。

### 8.3 系统性 `near-miss` 相关性压力测试与真实 TOPReward 阈值扫掠（`B=16`）

1. **【合成】人类评分相关性 `near-miss` 压力测试（真实标签 `reward ∈ {1..5}`，零混淆标注为 `"synthetic": true`）**：在 `qwen_visual` 上，当系统性只对 `reward == 4` 近失误注入 `60% / 85% / 100%` 假正例（其余评分准确率 `98%`）以及 `r ∈ {3,4}` 注入 `85%` 假正例时，`raw_vlm` 的 `hF1` 分别跌至 `0.852 / 0.814 / 0.797 / 0.707`（`r=4` 实测 FP 率 `0.610 / 0.872 / 1.000 / 0.855`）；`gate_ipw_loo_negprox_linear` 在四档均稳居 **`hF1=0.912 / 0.904 / 0.902 / 0.902`**（`hAcc=0.936 / 0.924 / 0.924 / 0.922`，`belowAcc=0–1/13`，`worstDelta >= -0.011`，将 `r=4` 误报降至 `0.352 / 0.407 / 0.393 / 0.286`）。
2. **【真实无噪声】TOPReward 锚点阈值平移扫掠（`delta ∈ {-0.6, -0.3, 0.0, +0.2, +0.5}`，`"synthetic": false`）**：在全 13 项真实任务、`qwen_visual (B=16)` 上，调整阈值平移改变了真实 Precision–Recall 工作点：`raw_vlm` 的 `hF1` 从 `0.566 (delta=-0.6, Prec=0.443, Rec=0.912)` 变至 `0.584 (-0.3)`、`0.562 (0.0)`、`0.559 (+0.2)` 与 `0.456 (+0.5, Prec=0.537, Rec=0.503)`。`gate_ipw_loo_negprox_linear` 在**全部 5 个真实工作点均达成 `belowAcc=0/13`**（`hF1=0.895 / 0.920 / 0.888 / 0.897 / 0.830`）。

### 8.4 纯 `Qwen3-VL-2B` 单模型解耦闭环汇流（`4` 任务 × `10` 配对种子，共 `160` 次闭环运行，`dinov2_loaded=False`）

基于 [results/decoupled_qwen_guarded/summary.json](results/decoupled_qwen_guarded/summary.json) 与 [decoupled_qwen_guarded.png](results/decoupled_qwen_guarded/decoupled_qwen_guarded.png)（10 标准种子 `19,23,29,31,37,41,43,47,53,59`，`--feature-backend qwen_visual --termination-mode env_horizon --no-bootstrap-on-trunc`，`fixed_k=8`，均匀 50/50 RLPD 采样以隔离验证头影响）。为使 `push_cube` 在物理截断协议下不于达标后将方块继续推离目标区，在 [src/cover/envs/tabletop_envs.py](src/cover/envs/tabletop_envs.py) `expert_action("push_cube")` 中补充了达标后小幅抬起悬停（`goal_terminated` 下不触发，对 `10/10` 种子均有 `15/15` 成功示范且 `clips=5`）。全套 **160 次闭环运行**均满足严格物理终止/截断解耦不变量（`done=0.0, trunc=80.0, both=0, neither=0, fp_with_done=0, all_done_trunc_unchanged_after_purify=True`），`max|Q|mean=1.067–1.244`，两个守护臂在 40/40 种子上均达到精确 `gate_ess=8.00, gate_active=1.00`：

| 任务 (`pre`) | 方法组 | `Last10` | `Final` | `AUC` | `f8/s8/s7` | `rFP (P1+P2)` | `newFP` / `newFN` | `q_conf` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `usb_insertion` (`1.1%`) | `future_only` | `4.2%` | `0.0%` | `2.1%` | `0/0/0` | `24.20 (23.90+0.30)` | `0.30` / `0.60` | `0.000` |
| `usb_insertion` (`1.1%`) | `relabel_uniform` | **`54.1%`** | **`60.0%`** | `22.3%` | `10/8/8` | `1.40 (0.00+1.40)` | `1.40` / `3.00` | `0.000` |
| `usb_insertion` (`1.1%`) | `relabel_guarded_insample` | **`54.1%`** | **`60.0%`** | `22.3%` | `10/8/8` | `1.40 (0.00+1.40)` | `1.40` / `3.00` | `0.000` |
| `usb_insertion` (`1.1%`) | `relabel_guarded_loo_negprox` | `5.1%` | `11.1%` | `3.4%` | `3/0/0` | `17.80 (1.30+16.50)` | `16.50` / `0.10` | `0.010` |
| `pick_cube` (`0.0%`) | `future_only` | `2.3%` | `3.3%` | `0.8%` | `0/0/0` | `17.80 (17.80+0.00)` | `0.00` / `0.20` | `0.000` |
| `pick_cube` (`0.0%`) | `relabel_uniform` | **`20.4%`** | **`25.6%`** | `5.9%` | `1/0/0` | **`0.00 (0.00+0.00)`** | `0.00` / `1.50` | `0.000` |
| `pick_cube` (`0.0%`) | `relabel_guarded_insample` | **`20.4%`** | **`25.6%`** | `5.9%` | `1/0/0` | **`0.00 (0.00+0.00)`** | `0.00` / `1.50` | `0.000` |
| `pick_cube` (`0.0%`) | `relabel_guarded_loo_negprox` | `14.2%` | `14.4%` | `4.2%` | `0/0/0` | `8.70 (0.00+8.70)` | `8.70` / `1.00` | `0.000` |
| `push_cube` (`4.4%`) | `future_only` | `21.0%` | `23.3%` | `8.6%` | `0/0/0` | `24.60 (22.80+1.80)` | `1.80` / `1.90` | `0.000` |
| `push_cube` (`4.4%`) | `relabel_uniform` | **`39.3%`** | **`53.3%`** | `23.5%` | `3/0/0` | **`4.90 (0.40+4.50)`** | `4.50` / `3.60` | `0.000` |
| `push_cube` (`4.4%`) | `relabel_guarded_insample` | `37.2%` | `48.9%` | `23.2%` | `3/0/1` | `5.20 (0.40+4.80)` | `4.80` / `3.40` | `0.000` |
| `push_cube` (`4.4%`) | `relabel_guarded_loo_negprox` | `28.2%` | `40.0%` | `23.6%` | `2/0/2` | `22.10 (2.20+19.90)` | `19.90` / `1.00` | `0.035` |
| `place_in_bin` (`3.3%`) | `future_only` | `14.7%` | `17.8%` | `13.6%` | `4/0/0` | `16.50 (11.10+5.40)` | `5.40` / `2.20` | `0.000` |
| `place_in_bin` (`3.3%`) | `relabel_uniform` | `24.4%` | `23.3%` | `11.2%` | `4/1/1` | `9.10 (0.10+9.00)` | `9.00` / `2.90` | `0.000` |
| `place_in_bin` (`3.3%`) | `relabel_guarded_insample` | `17.9%` | `18.9%` | `10.6%` | `2/0/0` | `9.10 (0.10+9.00)` | `9.00` / `2.40` | `0.000` |
| `place_in_bin` (`3.3%`) | `relabel_guarded_loo_negprox` | `19.4%` | `28.9%` | `9.5%` | `5/1/2` | `17.40 (0.60+16.80)` | `16.80` / `0.20` | `0.000` |
| **4 任务宏观均值** | `future_only` | `10.6%` | `11.1%` | `6.3%` | `4/0/0` (总/40) | `20.77` | `1.88` / `1.23` | — |
| **4 任务宏观均值** | `relabel_uniform` | **`34.6%`** | **`40.6%`** | **`15.7%`** | **`18/9/9`** (总/40) | **`3.85`** | `3.73` / `2.75` | — |
| **4 任务宏观均值** | `relabel_guarded_insample` | `32.4%` | `38.3%` | `15.5%` | `16/8/9` (总/40) | `3.92` | `3.80` / `2.58` | — |
| **4 任务宏观均值** | `relabel_guarded_loo_negprox` | `16.8%` | `23.6%` | `10.2%` | `10/1/4` (总/40) | `16.50` | `15.47` / `0.58` | — |

1. **配对显著性（精确双侧符号翻转检验）与跨后端对照**：
   - `usb_insertion`（`relabel_guarded_insample` 与 `relabel_uniform` 10/10 完全一致）：相对 `future_only` `last10 +49.9 pp (10W/0T/0L, p=0.00195)`、`final +60.0 pp (p=0.03125)`、`rFP -22.80 (p=0.00195)`、`postS8=68.6%`；同 10 种子下优于旧双模型 `DINOv2` 基线（[decoupled_core_control/summary.json](results/decoupled_core_control/summary.json)：`last10=53.4%, final=56.7%, s8=8/10, postS8=61.2%, rFP=0.30`）。
   - `pick_cube`（`relabel_guarded_insample` 与 `relabel_uniform` 10/10 完全一致）：相对 `future_only` `last10 +18.1 pp (9W/1T/0L, p=0.00391)`、`final +22.2 pp (p=0.03125)`、`rFP -17.80 (0W/0T/10L, p=0.00195)`，全 10 种子残余错奖彻底清零（`rFP=0.00`）。
   - `push_cube`：`relabel_uniform` 相对 `future_only` `last10 +18.3 pp (8W/0T/2L, p=0.04102)`、`final +30.0 pp (p=0.01562)`、`rFP -19.70 (p=0.00195)`；`relabel_guarded_insample` `last10 +16.2 pp (8W/0T/2L, p=0.05469)`、`final +25.6 pp (p=0.02344)`、`rFP -19.40 (p=0.00195)`、`s7=1/10`。
   - `place_in_bin`（适用边界，同 10 种子 `DINOv2` 对照 `relabel_uniform 32.2% / 27.8%, rFP=2.50`）：`relabel_uniform` 仅微升至 `24.4% (4W/0T/6L, p=0.31836)`、`rFP -7.40 (p=0.00977)`；`relabel_guarded_insample` 与其相比 `0W/8T/2L (p=0.500)`。
2. **40/40 种子机制归因完全验证（`unconf_surv` 一一对应 + 离线-闭环分化）**：
   - 全部 40 个种子上 `gate_active=1.0, gate_ess=8.0`。`relabel_uniform` 与 `relabel_guarded_insample` 的 Phase-2 规则在开闸时公式完全等价，两者在 40 种子中**仅于 `unconf_surv > 0` 的 4 个种子分叉**（`push_cube` seeds `37, 53` 与 `place_in_bin` seeds `37, 41`），其余 36/40 种子（`unconf_surv == 0`）数值逐项重合，严谨证实分叉唯一来源是 [conformal_purify.py](src/cover/conformal_purify.py) 在 Phase-1 对存活未确认正例写入软 `sigmoid` 奖励与硬二值 `1.0` 的梯度差异。
   - **离线-闭环分化稳定重现于 4 个任务**：`relabel_guarded_loo_negprox` 在 4 任务宏观 `rFP` 从 `3.85` 激增回 `16.50`（`usb_insertion` 相对 `relabel_uniform`: `-49.0 pp, 0W/0T/10L, p=0.00195`；`pick_cube`: `newFP +8.70, p=0.00195`；`push_cube`: `newFP +15.40, p=0.00195`；`place_in_bin`: `rFP +8.30, p=0.00781`），原因即高错奖 RL 探索期（Phase-1 VLM 错奖达 `11.1–23.9 / 25`）对 OOD 姿态触发 `ood_vlm_keep_soft` 并在均匀 TD 权重 `1.0` 下放行了 `3.30–16.90` 个 Phase-2 假正例。
3. **部署选型结论**：在跨 4 个连续控制任务的高噪声在线探索闭环 RL 中，应统一采用 **`relabel_guarded_insample`（纯 `qwen_visual` + IPW/Hájek LOO 不劣化门控 + Conformal 硬撤销，零 `DINOv2` 依赖）** 作为在线默认配置；`neg_proximity_revoke` 仅适用于高精度离线审计或与不确定性 TD 降权耦合。

---

## 9. 审稿人质疑清单：当前解决状态与诚实边界

1. **【已解决，含合成协议说明】系统性 `near-miss` 相关性压力测试与真实阈值扫掠**：已完成基于人类评分 `reward ∈ {1..5}` 的系统性 `near-miss` 相关性压力测试（显式标注为 `"synthetic": true`）与零合成噪声的真实 TOPReward 阈值平移扫掠（[vlm_rigor_ablation/summary.json](results/vlm_rigor_ablation/summary.json)）。
2. **【已解决，含低预算权衡说明】主动采样选择偏差修正（IPW + ESS 门控）**：已实现自归一化 Hájek 逆倾向加权 LOO 门控与 Kish ESS 门槛；闭环延迟随机反馈下倾向度精确（`8/25 = 0.32`, `ess = 8.00`），离线流式近似正性在 `B=16` 下稳健而在 `B=8` 下体现保守方差权衡。
3. **【已解决，含离线/在线机制分化说明】严格样本外 `conformal_threshold(mode="loo")`**：已消除离线 `q_conf=0.0` 退化（非零率 `15% -> 72–75%`），并定位出 `conformal_mode="loo"` 在 `neg_proximity_revoke` 开关上的关键分化：离线须搭配 `neg_proximity_revoke` 防过杀真成功，而在线高错奖 RL 探索中则须硬撤销防 OOD 漏放，且高维双视角仿真中 LOO 负例多数仍线性可分（`q_conf=0.000–0.035`）。
4. **【未解决（外部数据阻塞）】真实操作日志实证**：磁盘仍无真实机器人/人类操作日志，严禁以合成流替代；仅待用户提供真实 `.jsonl/.csv` 后直接运行 [audit_operator_logs.py](experiments/passive_feedback/audit_operator_logs.py) 即可产出实证。
5. **【已解决，含任务边界说明】纯单模型 `Qwen3-VL` 解耦闭环收敛验证**：已将 `qwen_visual` + `gate_ipw` 合流进 [run_decoupled_core_control.py](experiments/core_recovery/run_decoupled_core_control.py) 并完成 **4 任务 × 10 种子（`160` 次运行）** 配对验证（[decoupled_qwen_guarded/summary.json](results/decoupled_qwen_guarded/summary.json)）；4 任务宏观均值 `last10` 由 `10.6%`（`future_only`）升至 `32.4%–34.6%`，残余 `rFP` 由 `20.77` 降至 `3.85–3.92`，同时以 `place_in_bin`（`17.9%–24.4%, rFP=9.10`）清晰刻画高视觉模糊任务的适用边界。
6. **【已解决，保留部署权衡陈述】纯 `Qwen3-VL` 表征同源对比（`visual` vs. `llm_hidden` vs. `visual_llm`）**：实证确认 `qwen_llm_hidden` 在小样本线性头部存在预投影判别坍缩（`hF1=0.416`），纯视觉池化 `qwen_visual` 为最佳单模型分支，其 `pos_fp_dnorm`（`0.8502`）已与 `dinov2`（`0.8404`）持平，冷启动 `pos_fp` OOD-PPL AUROC（`0.760` vs. `0.805`）的剩余差距可坦诚表述为单模型轻量部署与异构强先验间的显式权衡。

---

## 10. 核心文件与验证索引

- **核心库模块**：[src/cover/verify.py](src/cover/verify.py)、[src/cover/online_head_verify.py](src/cover/online_head_verify.py)、[src/cover/conformal_purify.py](src/cover/conformal_purify.py)、[src/cover/rl_sac.py](src/cover/rl_sac.py)、[src/cover/transitions.py](src/cover/transitions.py)、[src/cover/log_audit.py](src/cover/log_audit.py)、[src/cover/usb_perception.py](src/cover/usb_perception.py)、[src/cover/ood_ppl.py](src/cover/ood_ppl.py)、[tabletop_envs.py](src/cover/envs/tabletop_envs.py)。
- **关键实验与绘图脚本**：[run_decoupled_core_control.py](experiments/core_recovery/run_decoupled_core_control.py)、[plot_decoupled_core_control.py](experiments/core_recovery/plot_decoupled_core_control.py)、[plot_decoupled_qwen_guarded.py](experiments/core_recovery/plot_decoupled_qwen_guarded.py)、[extract_qwen_llm_hidden_all13.py](experiments/roborewardbench/extract_qwen_llm_hidden_all13.py)、[eval_vlm_rigor_all13.py](experiments/roborewardbench/eval_vlm_rigor_all13.py)、[plot_vlm_rigor_all13.py](experiments/roborewardbench/plot_vlm_rigor_all13.py)、[eval_guarded_residual_all13.py](experiments/roborewardbench/eval_guarded_residual_all13.py)、[plot_guarded_residual_all13.py](experiments/roborewardbench/plot_guarded_residual_all13.py)、[audit_operator_logs.py](experiments/passive_feedback/audit_operator_logs.py)、[run_sim_ppl_ablation.py](experiments/ppl_ablation/run_sim_ppl_ablation.py)、[run_unified_oracle_uncapped.py](experiments/ppl_ablation/run_unified_oracle_uncapped.py)。
- **结果文件**：[vlm_rigor_ablation/qwen_llm_hidden_all13.npz](results/vlm_rigor_ablation/qwen_llm_hidden_all13.npz)、[vlm_rigor_ablation/summary.json](results/vlm_rigor_ablation/summary.json)、[vlm_rigor_ablation.png](results/vlm_rigor_ablation/vlm_rigor_ablation.png)、[decoupled_qwen_guarded/summary.json](results/decoupled_qwen_guarded/summary.json)、[decoupled_qwen_guarded.png](results/decoupled_qwen_guarded/decoupled_qwen_guarded.png)、[decoupled_core_control/summary.json](results/decoupled_core_control/summary.json)、[decoupled_core_control.png](results/decoupled_core_control/decoupled_core_control.png)、[guarded_residual_ablation/summary.json](results/guarded_residual_ablation/summary.json)、[guarded_residual_restore_ablation/summary.json](results/guarded_residual_restore_ablation/summary.json)、[guarded_residual_restore_ablation.png](results/guarded_residual_restore_ablation/guarded_residual_restore_ablation.png)、[multitask_main_5x10/sim_ppl_summary.json](results/multitask_main_5x10/sim_ppl_summary.json)、[unified_oracle_uncapped/summary.json](results/unified_oracle_uncapped/summary.json)。
- **测试文件**：[test_vlm_rigor_upgrades.py](tests/test_vlm_rigor_upgrades.py)、[test_decoupled_core_control.py](tests/test_decoupled_core_control.py)、[test_log_audit.py](tests/test_log_audit.py)、[test_guarded_residual_verify.py](tests/test_guarded_residual_verify.py) 等全套单测目录 [tests/](tests)。
- **最新构建与测试验证**：在最后一次 `.py` 修改后执行 `compileall -q`（`src / experiments / tests`）退出码 `0`；执行 `MUJOCO_GL=egl /home/michael/miniconda3/envs/gym_hil/bin/python -m unittest discover -s /home/michael/CoVeR/tests -v`，共 **63 项单元测试全部通过（`Ran 63 tests in 13.697s, OK`）**。
