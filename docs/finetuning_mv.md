# 方法 (4)：RIFE 加运动向量和深度作为额外输入

在 City 数据（夹 1 帧，30 → 60fps）上，从 RIFE 论文模型开始微调。网络在 `rife/model/IFNet_mv.py`，训练和评测在 `train_mv.py`（单卡）。和 `train.py` / `GameDataset` 是两套独立的代码，互不影响。

## 网络

RIFE 的第一级（block0）照常估一个粗光流。新加的小网络 `MVGate` 给每个像素算两个权重 g（I0 一侧、I2 一侧），把粗光流换成运动向量光流的一部分：

```
光流 = RIFE 光流 + g × (运动向量光流 − RIFE 光流)，g ∈ [0, 1]
```

之后 block1、block2 照常在这个光流上修正，老师和蒸馏不变。

- **起点几乎就是原 RIFE：** g = sigmoid(logit)，最后一层权重为 0、偏置为 −8，所以 g = 0.00034，粗光流最多被拉动约 0.05 像素。已核对：未训练时在三段镜头上和存档的 RIFE 结果逐组相差不超过 0.004 dB。
  - 最初试的是"零初始化 + 截断到 [0, 1]"。普通截断在 g < 0 后就收不到梯度；直通截断又让 logit 无限变大，200 步内门控和 block0 的梯度就爆到了 1e16。
- **门控输入不往回传梯度：** 门控读 block0 的光流，但不通过这条路把梯度传回 block0。
- **门控的输入：** I0、I2；两边分别按两种光流取到的颜色，以及两边取色之差；两种光流；有没有 I2 像素落到这个像素上；I2、I0 两个表面的逆深度和它们的相对差。
- **运动向量光流：** 用两段拼接 v3 投射到中间帧、补过洞的位移（中间帧 → I0），中间帧 → I2 取它的负值。只用了插帧时拿得到的信息。
- **新增参数：** 门控 17.7 万，RIFE 本身 1,070 万。

## 数据

| 文件 | 内容 |
|---|---|
| `<shot>_u8.npy` (N,720,1280,16) uint8 | 0:3 RIFE 结果，3:6 两段拼接 v3，12:15 真值（RGB），15 像素来源（2 = 落进来，1 = 补缝，0 = 洞） |
| `<shot>_f16.npy` (N,720,1280,4) float16 | 0:2 中间帧 → I0 的位移（像素），2 投射到中间帧的 I2 逆深度（1/m），3 取色位置上的 I0 逆深度 |
| `<shot>_index.csv` | 每组的 I0、中间帧、I2 帧号 |
| `<shot>_band.npy` | 评测用的深度边缘带（可选） |
| `<shot>_ends.npy` (N,720,1280,6) uint8 | I0、I2（RGB），由 `tools/pack_city_frames.py` 从 PNG 打包 |

前四种是融合网络 (8) 导出的数据（`--data`，默认 `~/fusion_data`），最后一种在 `--frames`（默认 `~/finetune_data`）。

组和剔除规则与 (8) 完全相同，共 2,246 组：SlowSidewalkPan 只用中间帧 ≥ 35 的组，StraightawaySweep 只用中间帧 ≤ 521 的组。打包时每 10 组抽查一次，真值 PNG 和 `_u8.npy` 逐像素一致。

## 训练

- **划分：** 留一段交叉验证，7 折。每折 1 段测试、1 段验证、5 段训练；验证段取测试段的下一段（CloverSweep → HighwaySweep → SlowSidewalkPan → StreetToSkyline → SkylineToStreet → StraightawaySweep → CarCarsh → CloverSweep）。
- **挑检查点（`--select`，默认 `last`）：** 用第 20,000 步，也就是训练结束时的模型。验证段每 1,000 步评一次，只作记录。每 1,000 步存一份检查点（`--keep-every`），换规则时不用重训，用 `--eval-only` 重新评测就行。
  - 原来的规则是按验证 PSNR 挑，第 0 步（原模型）也参加。前三折（CarCarsh、HighwaySweep、StraightawaySweep）里有两折挑中了第 0 步：它们的验证段 CloverSweep、CarCarsh 和测试段差别很大，微调后的模型在验证段上一次也没超过原模型。可同一个模型在 StraightawaySweep 测试段上比原 RIFE 高 4.7 dB。
  - 规则是看过这三折之后才改的；剩下四折在改完之后才跑。按验证挑的结果另存为 `metrics_valselect.csv`、`summary_valselect.json`。
- **损失：** 拉普拉斯 L1 + 老师的拉普拉斯 L1 + 0.1 × 门控监督。**不用蒸馏**（RIFE 原来是 0.01 × 蒸馏，`--w-distill` 可以打开）。
- **优化：** AdamW，权重衰减 1e-3。原有权重峰值学习率 3e-5，门控 3e-4；预热 500 步后余弦衰减到 1%。共 20,000 步，batch 4，512×512 小块，fp32，梯度裁剪到范数 1。
- **增广：** 和 `GameDataset` 一样，包括颜色通道顺序、上下 / 左右翻转、旋转 90°，位移跟着变换。不对调 I0 和 I2。已核对：32 种组合下，按位移取色得到的 PSNR 完全一样。
- **门控监督 `--gate-sup`（默认 0.1）：** 训练时用真值判断每个 8×8 块里哪种光流（运动向量，或 block0 的光流）取色明显更准，对门控的 logit 加二元交叉熵，把 g 拉向那一边。只靠图像损失的梯度是局部的，两种光流差几十像素时看不出哪个更好；冒烟测试里不加它，门控始终没打开。

### 为什么和 RIFE 原来的设置不同（冒烟测试，每段前 20 组，600 步）

| 改动 | 原因 |
|---|---|
| 去掉蒸馏 | 老师能看到真值，在 City 的大运动上学出几百像素的光流，蒸馏再把学生往那边拉。带蒸馏时，连训练段都比原模型差（CarCarsh 16.06 → 14.45 dB，StraightawaySweep 30.09 → 28.78）；去掉后变好（17.04、30.54），验证段 SlowSidewalkPan 40.50 → 40.90 |
| 512 小块 | City 的运动有 100–200 像素，256 的小块里多数对应点在块外。有一次用 256 小块时，原 RIFE 微调 200 步内就崩了 |
| 梯度裁剪 | 不裁剪时，600 步内梯度范数从 1–3 跳到 8 万 |

去掉蒸馏、用 512 小块以后，门控版的结果（600 步，PSNR dB）：

| 镜头 | RIFE | concat v3 | 方法 (4) |
|---|---|---|---|
| HighwaySweep（测试，没训练过） | 23.24 | 32.57 | 33.20 |
| StraightawaySweep（训练） | 30.09 | 31.88 | 32.70 |
| SlowSidewalkPan（验证） | 40.50 | 37.69 | 40.89 |
| CarCarsh（训练） | 16.06 | 15.00 | 16.62 |

不训练、直接让论文模型全用运动向量光流（g = 1）时，七段平均 PSNR 从 33.44 升到 33.75（每段每 10 组取 1），但 CarCarsh 从 27.65 掉到 24.83。所以要学门控，不能一律替换。

```bash
# 打包 I0 / I2（一次，约 2 分钟）
~/rife/.venv/bin/python tools/pack_city_frames.py
# 冒烟测试（约 1 分钟；完整一折 20,000 步约 45–50 分钟，RTX 5080）
~/rife/.venv/bin/python train_mv.py --test highwaysweep --limit-groups 20 --iters 400 --warmup 100 --val-every 200 --run smoke
# 三折 / 七折
~/rife/.venv/bin/python train_mv.py --test carcrash,highwaysweep,straightawaysweep --run mv_v1
~/rife/.venv/bin/python train_mv.py --test all --run mv_v1
# 同样设置、不用运动向量（方法 (3)）
~/rife/.venv/bin/python train_mv.py --test all --run ft_v1 --no-mv
```

## 输出

`<out>/<run>/<测试镜头>/` 下有：

- `log.csv`：每次验证的损失、梯度范数、验证 PSNR / LPIPS、门控平均值；
- `metrics.csv`：逐组的 PSNR、SSIM、边缘带 / 洞 / 补缝区 PSNR、LPIPS，同时列出 RIFE 和两段拼接的分数，可以逐组配对比较；
- `summary.json`；
- `model.pt`：拿去测试的那个检查点；
- `pred/<帧号>.png`：结果帧；
- `g/<帧号>.png`：门控，红 = I0 一侧，绿 = I2 一侧。

七折汇总在 `<out>/<run>/summary_folds.csv`。检查点先写到 WSL 盘上的 `--ckpt`，写 `/mnt/c` 失败时会重试。
