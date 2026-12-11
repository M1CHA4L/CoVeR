# 上机前实验索引

| 实验 | 已测结果 | 适用范围 |
|---|---|---|
| 引导式 Panda 抬方块 | 第 55 回合保存的策略在 12 个新起点均成功，另 20 个起点复测全部成功 | MuJoCo，状态 SAC，模拟器核验 |
| 引导式 USB 插入 | 第 35 回合保存的策略在 12 个新插座起点均成功，另 20 个起点复测全部成功 | MuJoCo，插头预先固定于夹爪 |
| USB 配对奖励对照 | CoVeR 4/4 组达到连续三次至少 8/9，静态 ResNet-10 为 3/4。第 80 回合两组各 4 个种子的盲测均为 32/32 | 共享状态 SAC，双方各四个种子，计时使用模拟器核验 |
| 真机抬木块录像 | 6 段成功和 3 段失败。默认 Qwen 3/9，校准后 Qwen 7/9，CoVeR 7/9。校准后 Qwen 有 0 个 FP 和 2 个 FN，CoVeR 有 1 个 FP 和 1 个 FN | 同批已录制视频，逐段留出，当前真机闭环待实测 |

四种子 USB 对照中，静态分类器首次和最终均有 8 个错奖。CoVeR 首次下发了 25 个错奖，重标后 Replay 中剩余 2 个。两组使用同一批示范、训练步长、环境和评估起点。静态分类器使用 180 张训练图和 60 张校准图；CoVeR 从共享示范取成功锚点，在达标前接受了 21–28 次模拟器核验。双方均达标的三对中，CoVeR 的准备加训练总耗时为约 24–34 秒，静态分类器为约 37–48 秒。在线用时逐种子有快有慢。

- [USB 逐种子记录](../results/usb_reward_comparison/paired_metrics.csv)
- [USB 实验协议](../results/usb_reward_comparison/protocol.json)
- [USB 复现代码](../experiments/usb_insertion/compare_rewards.py)
- [引导抬方块](../results/guided_sim/lift.json)与[引导 USB 插入](../results/guided_sim/usb.json)
- [奖励纠正与 Replay 重标归因](../results/recovery_attribution/summary.json)
- [真机影子与主动实验流程](../experiments/real_ur7e/README.md)

真机原始录像、示范文件和现场日志由实验者保存在本地机器。真机首次实验会记录独立人工真值、在线核验耗时和物理设备实际运行情况。
