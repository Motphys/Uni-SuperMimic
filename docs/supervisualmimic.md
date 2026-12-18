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
- 迁移：Uni-SuperMimic 的 learner、replay 和 mjwarp 环境，UniRay 批量深度射线，原算法双 encoder、共享 decoder、latent alignment、48 个地形 probes 和延迟/噪声语义。真实观测与 replay history 加 encoder bias，想象观测不加；WM 只对 state/action 做 running normalization，context/probes 保持固定预处理。首段使用 `db79334`，恢复段使用 `4d55c70`；后者只加入数学等价的特征复用、设备端 mocap 写入、日志和评估兼容修复，不改变训练超参数。
- 硬件：7 × NVIDIA RTX 6000D（每张 85,651 MiB），每卡一个独立训练进程；不同设备的绝对时间仅并列呈现，不做归一化对齐。
- 数据：Parkour16 train/held-out 为 1322/296 clips，PHP5 为 266/30 clips；训练只用 variants 0–7，评估只用 8/9。
- 正式复现预算：Parkour16 90,001 iterations（保存 90k checkpoint），PHP5 20,001 iterations（保存 20k checkpoint），4096 environments。每次 iteration 采集一步，首个 iteration 训练，此后按 0.4 updates/environment-step 的原仓 `Ratio` 序列训练，不用“每次更新前采集 2.5 步”的异口径调度。

## 原仓复现结果

原仓 Parkour16 三种子和 PHP5 均已完成训练与评估；数值由远端日志和逐片段评估 JSON 汇总，不使用训练 reward 代替论文 success。Parkour16 主列是 variant 8 上 clock/commander 先取均值、再对 75k/80k/85k/90k 四个快照取均值。

| 数据集 | Seed | Checkpoint | Variant / schedule | 成功数 | 训练时间 | 吞吐 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Parkour16 | 0 | 90k | 8 / 最后四快照均值 | **146.50**（90k：149 / 154） | 8:20:33 | 2.997 iterations/s（全程平均） |
| Parkour16 | 1 | 90k | 8 / 最后四快照均值 | **159.00**（90k：152 / 161） | 8:21:56 | 2.988 iterations/s（全程平均） |
| Parkour16 | 2 | 90k | 8 / 最后四快照均值 | **162.25**（90k：162 / 167） | 8:21:25 | 2.992 iterations/s（全程平均） |
| Parkour16 | 三种子均值 | 90k | 8 / 最后四快照均值 | **155.92** | 约 8:21:18 | 约 2.99 iterations/s |
| Parkour16 | 0 / 1 / 2 | 90k | 9 / clock / commander | 147/153、158/162、166/164 | 同上 | 同上 |
| PHP5 | 0 | 20k | 8 / clock | 20/20 | 1:53:31 | 2.936 iterations/s（含启动平均） |
| PHP5 | 0 | 20k | 9 / clock | 19/20 | 同上 | 同上 |
| PHP5 | 0 | 20k | 8/9 / clock 合计 | **39/40** | 1:53:31 | 同上 |
| PHP5 | 0 | 20k | 8/9 / commander 合计 | **37/40**（19+18） | 同上 | 同上 |

Parkour16 汇总产物为 `original_parkour_seed{0,1,2}_scores/summary.json`；每个目录含 75k/80k/85k/90k 的 clock/commander 逐片段 JSON。90k 单障碍（83）/多障碍（102）成功数分别为：seed0 clock 76/73、commander 74/80；seed1 clock 75/77、commander 78/83；seed2 clock 80/82、commander 81/86。PHP5 评估产物为 `php5_seed0_it20000_v8.json` 和 `php5_seed0_it20000_v9.json`，逐 variant 分别评估 20 个有障碍片段。训练目录为 `logs/SuperVisualMimic-G1/2026-12-17_15-05-14`，`info.json` 的训练耗时为 6811.40 秒（含启动），对应平均 2.936 iterations/s。这里报告的是 20k 单 checkpoint、两种 variant 的 clock 描述性汇总，不冒充原仓 clock/commander 与最后四快照联合的最终 run score，也不把训练 reward 作为成功数。

## 本仓迁移结果

正式训练已启动，种子和运行目录为 Parkour16 seed0/1/2：`runs/supervisualmimic_parkour_seed0_003`、`runs/supervisualmimic_parkour_seed1_001`、`runs/supervisualmimic_parkour_seed2_001`；PHP5 seed0：`runs/supervisualmimic_php_seed0_004`。均使用上述语义一致的提交、4096 environments、每次 iteration 采集一次和采集 CUDA graph。最终成功数只来自完整训练 checkpoint 的 held-out 评估。诊断性 seed1 clock 在 70k/75k 分别为 139/138（`diagnostics/`）；80k 正式评估中 seed1/2 clock 为 154/141，原仓对应为 165/153；seed1/2 在 85k 分别为 149/166，原仓对应为 162/166。上述中间值仅用于观察训练轨迹，不计入最终四快照均值。

| 数据集 | Seed | Checkpoint | Variant / schedule | 成功数 | 训练时间 | 吞吐 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Parkour16 | 0 | 90k | 8 / 最后四快照均值 | **146.13**（90k：151 / 162） | 约 13:20:00 | 约 1.88 iterations/s（全程平均）；约 2.19（恢复段稳态） |
| Parkour16 | 1 | 90k | 8 / 最后四快照均值 | **150.75**（90k：154 / 161） | 约 12:11:24 | 约 2.05 iterations/s（全程平均） |
| Parkour16 | 2 | 90k | 8 / 最后四快照均值 | **152.38**（90k：156 / 150） | 约 12:06:42 | 约 2.06 iterations/s（全程平均）；约 2.20（恢复段稳态） |
| Parkour16 | 三种子均值 | 90k | 8 / 最后四快照均值 | **149.75** | 约 12:32:42 | 约 1.99 iterations/s（全程平均） |
| PHP5 | 0 | 20k | 8/9 / clock 合计 | **39/40**（20+19） | 2:43:10（9789.82 秒） | 2.04 iterations/s（含启动平均）；约 2.10（长训稳态） |
| PHP5 | 0 | 20k | 8/9 / commander 合计 | **40/40**（20+20） | 同上 | 同上 |

Parkour16 三种子的最后四快照均值为 146.13/150.75/152.38，总均值 149.75；原仓为 146.50/159.00/162.25，总均值 155.92。90k clock/commander 分别为 151/162、154/161、156/150，原仓为 149/154、152/161、162/167。variant 9 的 90k clock/commander 分别为 160/159、150/162、156/152，原仓为 147/153、158/162、166/164。

PHP5 迁移产物在 `runs/supervisualmimic_php_seed0_004/scores/`：variant 8/9 的 clock 分别为 20/20 和 19/20，与原仓逐项一致；commander 两个 variant 均为 20/20。训练在 20,001 iterations 正常结束，使用 20k checkpoint 评估。原仓 commander 合计为 37/40；因此在本单 checkpoint 上，原仓 clock/commander 平均为 38/40，迁移平均为 39.5/40，论文为 40/40。

## 对比与效率分析

- **Parkour16 效果**：论文三种子均值 166.7/185，本次原仓 90k 为 155.92/185，少 10.78 个片段。论文为 100k，本次为 90k，且设备不同，不能把差异单独归因于设备或实现。迁移三种子最后四快照均值 149.75/185，比本次原仓低 6.17，比论文均值低 16.95；seed0 与原仓只差 0.375，主要差距来自 seed1/2。迁移已达到原仓同量级，但没有逐 seed 完全复现。
- **PHP5 效果**：论文 40/40；原仓本次 clock/commander 平均 38/40，迁移平均 39.5/40。迁移 variant 8/9 的 clock 与原仓完全一致，commander 更高，说明迁移策略在该主实验上达到原仓同量级。
- **Parkour16 效率**：原仓三种子全程平均约 2.99 iterations/s。迁移首段长训稳态约 1.77–2.05 iterations/s，恢复段经 motion-goal 复用、设备端 mocap 写入和图优化后约 2.20 iterations/s；20-iteration 短基准曾测得 3.43 iterations/s，但不能代表长训，因此不宣称整体快于原仓。
- **PHP5 效率**：原仓含启动平均 2.936 iterations/s、耗时 6811.40 秒；迁移含启动平均约 2.04 iterations/s、耗时 9789.82 秒，迁移约为原仓 1.44 倍 wall-clock。
- **实现与验证**：视觉参考 FK 缓存、逐步 reward/critic 输入复用、UniRay graph-safe alias、采集 CUDA graph 均用于降低冗余；最终代码通过 465 个非 slow 测试、479 个全量测试及发行构建。UniRay 的 macOS/Metal 个别 CI 任务被平台取消，已在对应 PR 注明，不列为通过。

## 可复现命令与产物

训练与评估均在 `ssh 86` 上执行。原仓复现保持源码不变，三个 Parkour16 进程分别使用 GPU0/1/2 和 seeds 0/1/2：

```bash
cd ~/SuperVisualMimic-repro
CUDA_VISIBLE_DEVICES=<gpu> WANDB_MODE=disabled UV_FROZEN=1 \
  uv run svm train --clips parkour16 --runner.max-iterations 90001 \
  --num-envs 4096 --env.seed <seed>
# 日志：~/svm-repro-runs/parkour16_seed<seed>_gpu<gpu>.log
# 评分：~/svm-repro-runs/original_parkour_seed<seed>_scores/
```

原仓评估专用环境修复并验证为 `torch 2.14.1+cu130`、`triton 3.8.0`、`torch.cuda.is_available() == True`；错误的 XPU 环境评估没有计入结果。每个 75k/80k/85k/90k 快照使用 `svm eval --clips parkour16 --variant 8`，分别运行默认 clock 和 `--commander.enabled True`，再运行 `unisupermimic-visual-eval --score-dir ... --output .../summary.json` 汇总。

迁移首段命令为：

```bash
cd ~/Uni-SuperMimic
CUDA_VISIBLE_DEVICES=<3/4/5> .venv-cuda/bin/unisupermimic-train visual-parkour \
  algo.seed=<seed> algo.iterations=90001 \
  training.log_dir=runs/supervisualmimic_parkour_seed<seed>_<run>
```

中断后从同一目录的 `last.pt` 恢复，恢复提交为 `4d55c70`，评估循环与 inference 地形缓存修复为 `5cf3725`：

```bash
CUDA_VISIBLE_DEVICES=<3/4/5> .venv-cuda/bin/unisupermimic-train visual-parkour \
  algo.seed=<seed> algo.iterations=90001 algo.resume=true \
  algo.load_run=runs/supervisualmimic_parkour_seed<seed>_<run>
```

PHP5 使用 `visual-php`、`algo.iterations=20001`，最终目录 `runs/supervisualmimic_php_seed0_004`。迁移评分使用 `unisupermimic-visual-eval --motion-file data/library/<dataset>_test.pt --variant 8 --schedule <clock|commander>`；PHP 另外执行 variant 9 和 `--combine ... --profile php20`。

相关 PR：

- [Uni-SuperMimic#104](https://github.com/Motphys/Uni-SuperMimic/pull/104)：本仓实现与报告。
- [UniLab#2744](https://github.com/Motphys/UniLab/pull/2744)：off-center pinhole intrinsics。
- [UniLab#2746](https://github.com/Motphys/UniLab/pull/2746)：Torch mocap 位姿写入类型契约。
- [UniSim#639](https://github.com/unilabsim/unisim/pull/639)：mocap tensor reset。
- [UniRay#26](https://github.com/unilabsim/uniray/pull/26)：deferred BVH refit。
- [UniRay#28](https://github.com/unilabsim/uniray/pull/28)：graph-safe tensor aliases。

原定截止时间为次日 10:00；长训及会话中断导致该节点未达成，本报告按实际完成时间记录，不把未完成项写成完成。
