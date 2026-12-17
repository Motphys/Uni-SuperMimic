# SuperVisualMimic 主实验复现与迁移报告

## 范围与口径

本报告只覆盖主实验：Parkour16 和 PHP5，不包含跨模拟器、障碍接触消融、联合训练消融、推搡、实机或命令跟随实验。论文来源为 [Super Visual Mimic: Learning Perceptive Humanoid Control in Hours](https://arxiv.org/abs/2612.23596) 和[项目页](https://supervisualmimic.github.io/)。

主指标是 held-out 障碍试验的成功数：机器人必须穿越路线中的全部障碍，并在片段结束时保持站立。Parkour16 包含 83 个单障碍片段和 102 个多障碍路线，共 185 个片段；PHP5 的论文口径为 20 个片段 × 两个 held-out 地形 variants，共 40 次试验。评估时不向视觉策略提供参考运动，物理和本体感知使用 nominal 设置，但保留深度噪声与 3–4 控制步延迟。`goal_radius` 和中途 `strayed` 不计入 headline success。

训练计时排除策略评估。论文 Parkour16 默认配方为 100,000 iterations，README 快捷复现为 90,000 iterations；二者不是同一 checkpoint 预算。PHP5 快捷复现为 20,000 iterations。

## 论文结果

| 数据集 | 指标 | 论文结果 | 训练设备与时间 |
| --- | ---: | ---: | --- |
| Parkour16 | 成功数 /185，三种子均值 | **166.7 [164.4, 167.9]** | 单张 NVIDIA RTX PRO 6000 Blackwell，约 7.6 GPU-h（100k） |
| Parkour16 variant 8，最终 checkpoints seeds 1/2/3 | 成功数 /185 | **162 / 173 / 165** | 同上 |
| Parkour16 variants 8/9，三种子汇总 | clock / progress | **998/1110 / 1007/1110** | 同上 |
| PHP5 | 成功数 /40 | **40/40** | 单张同型号 GPU，1.3–1.6 GPU-h 达到 |

论文还报告 Parkour16 README 90k 配方三次平均 6.9 h、PHP5 20k 配方三次平均 1.6 h。原仓 baselines 文档中的 100k final-score 数值为 162.9/163.9/154.9，与论文表格口径不同，本报告不将其混入论文主表。

## 实验设置

- 原仓：`SuperVisualMimic/SuperVisualMimic` commit `6db2a228973fe1f2b6962bb3fbda704062ad55df`，不修改源码。
- 迁移：Uni-SuperMimic 的 learner、replay 和 mjwarp 环境，UniRay 批量深度射线，原算法双 encoder、共享 decoder、latent alignment、48 个地形 probes 和延迟/噪声语义。
- 硬件：7 × NVIDIA RTX 6000D（每张 85,651 MiB），每卡一个独立训练进程；不同设备的绝对时间仅并列呈现，不做归一化对齐。
- 数据：Parkour16 train/held-out 为 1322/296 clips，PHP5 为 266/30 clips；训练只用 variants 0–7，评估只用 8/9。
- 正式复现预算：Parkour16 90,001 iterations（保存 90k checkpoint），PHP5 20,001 iterations（保存 20k checkpoint），4096 environments。

## 原仓复现结果

实验正在执行；最终数值由远端日志和逐片段评估 JSON 汇总，不使用训练 reward 代替论文 success。

| 数据集 | Seed | Checkpoint | Variant / schedule | 成功数 | 训练时间 | 吞吐 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Parkour16 | 0 / 1 / 2 | 90k | 8 / clock | 待评估 | 待汇总 | 待汇总 |
| PHP5 | 0 | 20k | 8/9 / clock | 待评估 | 待汇总 | 待汇总 |

## 本仓迁移结果

实现完成端到端 smoke 后启动，正式结果只来自完整训练 checkpoint。

| 数据集 | Seed | Checkpoint | Variant / schedule | 成功数 | 训练时间 | 吞吐 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Parkour16 | 0 / 1 / 2 | 90k | 8 / clock | 待评估 | 待汇总 | 待汇总 |
| PHP5 | 0 | 20k | 8/9 / clock | 待评估 | 待汇总 | 待汇总 |

## 对比与效率分析

待完整训练与评估后填写。对比将区分论文 100k 数字与本次 90k 数字，并分别报告单障碍、多障碍路线、wall-clock、steady-state iterations/s、数据采集/WM/policy/render 分段耗时和显存峰值。

## 可复现命令与产物

最终报告将记录每个进程的完整命令、代码 commit、依赖版本、日志目录、checkpoint、评估 JSON 和 PR 链接。
