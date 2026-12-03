# Auto-AVSR 单卡复现代码（mmengine 工程）

按 [`AutoAVSR_复现指南.md`](./AutoAVSR_复现指南.md) 的 **T2（训练管线核验）** 实现：
数据 → 模型 → 训练 → 评测 → 单条推理，全部可直接跑；**不需要下载数据集**也能用合成数据
把整条链路跑通（`tools/make_dummy_data.py`）。

> T1（用官方 ckpt 复现 20.3 / 0.93）请继续用官方 `auto_avsr` 仓库：本仓库的
> `state_dict` key 与官方不同，权重不互通（见下文「与官方的差异」）。

---

## 1. 为什么是 mmengine，而不是 mmpretrain 的模型库

mmpretrain 是**图像分类/检索**框架：`BaseClassifier + ClsHead`，没有 CTC、没有
attention decoder、没有音视频双流，也没有变长帧 batch。把 AVSR 硬塞进 `ClsHead`
只会得到一个四不像。

但 mmpretrain 的**工程约定**（`Registry + Config + Runner + BaseDataset +
BaseMetric + Hook`）正是我们要的，而它们全部来自 **mmengine**（mmpretrain 自己就
建在它上面）。所以本仓库：

- 运行时用 mmengine：`Runner` / `Config` / `_base_` 继承 / `ParamSchedulerHook` /
  `CheckpointHook` / `WERMetric` 等；
- 组件注册进 mmengine 的全局 registry（`MODELS`/`DATASETS`/`TRANSFORMS`/`METRICS`/
  `FUNCTIONS`/`DATA_SAMPLERS`），与 mmpretrain 完全同一套机制；
- 因此装了 mmpretrain 之后，配置里可以直接写 `type='mmpretrain.ResNet'` 之类混用它
  的组件（mmengine 会按 scope 解析），不需要改我们的代码；
- 私有 registry 只有两个：`TOKENIZERS`、`READERS`（scope = `autoavsr`）。

---

## 2. 目录结构

```
autoavsr/
├── datasets/
│   ├── readers.py        # MP4 / NPY / WAV 读取后端
│   ├── transforms.py     # 对齐官方 transforms（crop/grayscale/time-mask/noise/...）
│   ├── lrs3.py           # AVSRDataset：读 label csv
│   ├── samplers.py       # ByFrameCountBatchSampler（按帧数动态组 batch）
│   └── collate.py        # 变长 padding（target 用 -1）
├── models/
│   ├── backbones/        # 3D-Conv+ResNet18 视觉前端、1D-ResNet18 音频前端
│   ├── blocks/           # Conformer encoder、Transformer decoder、相对位置注意力
│   ├── necks/fusion.py   # proj_encoder(512→768)、AV 融合 MLP(1536→8192→768)
│   ├── heads/ctc_att.py  # CTC + label-smoothing CE（0.1 / 0.9）
│   └── recognizer.py     # AutoAVSR：三种模态共用，train/val/test step
├── evaluation/
│   ├── beam_search.py    # attention beam + CTC 前缀重打分
│   └── metrics.py        # WER / Loss
├── engine/
│   ├── schedules.py      # epoch→iteration 的 warmup+cosine 换算
│   └── hooks.py          # 最后 K 个 ckpt 平均、batch_sampler 逐 epoch 换种子
├── tokenizer.py          # SentencePiece（官方词表）/ Dummy
├── structures.py         # RecogSample（mmengine 预测结果容器）
└── utils/checkpoint.py   # torch>=2.6 的 weights_only 兼容加载
configs/
├── _base_/{models,datasets,schedules,default_runtime}.py
├── vsr/vsr_lrs3_23h.py   # 23 h 从头训（lr 2e-4，指南 §5.3 的 T2）
├── vsr/vsr_lrs3_438h.py  # 438 h（指南里标注要 19–20 天的那一档）
├── asr/asr_lrs3_23h.py
├── avsr/avsr_lrs3_eval.py
└── _smoke_/{vsr_dummy,asr_dummy}.py   # 假数据最小闭环
tools/
├── train.py test.py demo.py run_bg.sh   # run_bg.sh：tmux/nohup 后台启动
├── check_model.py          # 打印参数量，对照论文 §3.3
├── check_paths.py          # 打印配置里各路径的解析结果（换机器先跑）
├── check_train.py          # 训练前自检：读一批真实数据 + 前向反向 + 显存/速度
├── build_labels_from_text.py  # label 词表不匹配时，用 text+官方 spm 重建 token id
├── inspect_tensorboard.py  # 不开网页检查 events 里的曲线（ssh 排查用）
├── make_dummy_data.py      # 造合成数据（npy + wav + csv）
├── check_labels.py         # label csv 体检（段数/小时数/token 越界/缺文件）
├── merge_labels.py         # 合并分片（groups>1 才有意义）
├── limit_length.py         # 按帧数过滤（23 h 子集，--max-length 100）
└── filter_by_duration.py   # 原始视频按时长筛 + 硬链接镜像（指南 §3.4）
tests/test_smoke.py         # 14 个 CPU 单测（形状/数值/解码/WER/sampler）
```

---

## 3. 快速开始（无需数据集，5 分钟）

```bash
cd /public2/yijun-qian/AutoAVSR_Replication      # 仓库位置（本机）
pip install -r requirements.txt      # torch/torchvision/numpy/mmengine/tensorboard
# 或者：pip install -e .

# 1) 造合成数据：12 条训练 + 4 条测试（96x96 npy 帧 + 16 kHz wav + label csv）
python tools/make_dummy_data.py

# 2) 训练（CPU 也能跑，2 epoch 约 5 秒）
python tools/train.py configs/_smoke_/vsr_dummy.py

# 3) 评测（beam search + WER，逐句结果写到 tsv）
python tools/test.py configs/_smoke_/vsr_dummy.py \
    --checkpoint work_dirs/vsr_dummy/model_avg_2.pth \
    --dump-file work_dirs/vsr_dummy/pred.tsv

# 4) 单条推理
python tools/demo.py configs/_smoke_/vsr_dummy.py \
    --checkpoint work_dirs/vsr_dummy/model_avg_2.pth \
    --video dummy_data/lrs3/lrs3_video_seg16s/test_0000.npy --device cpu

# 5) 单测
python -m pytest tests/test_smoke.py -q

# 6) 看曲线（训练时已自动写 events；详见 §5）
tensorboard --logdir /public2/yijun-qian/AutoAVSR_Replication/work_dirs --port 6006
```

预期结果：训练 loss 从 ~21 降到 ~19（VSR，视频是随机噪声，学不到东西）；
`asr_dummy.py` 训练 40 epoch 后 loss 从 ~22 降到 ~7、`decoder_acc` 到 0.8+，
在**训练集**上测 WER ≈ 46%（合成数据只用于验证链路，不要拿它的绝对值说事）。
两个 smoke 配置里 `model.decode.min_len=2`，是为了避免未训练模型第一步就吐 `<eos>`
得到空串——真实训练请用默认 `min_len=0`。

---

## 4. 真实 LRS3 流程（本机路径已写进配置）

### 4.1 数据与依赖位置

| 用途 | 路径 | 在哪配 |
|---|---|---|
| 预处理数据根目录 | `/public/dataset/LRS3_preprocessed` | `configs/_base_/datasets/*.py` 的 `data_root` |
| 视频 + 音频 | `/public/dataset/LRS3_preprocessed/lrs3/lrs3_video_seg16s/*.mp4` + `*.wav` | 代码按 `root/lrs3/<rel_path>` 拼 |
| 转写文本（不读） | `/public/dataset/LRS3_preprocessed/lrs3/lrs3_text_seg16s/*.txt` | — |
| label csv（重建后） | `/public2/yijun-qian/AutoAVSR_Replication/data/labels/*.csv` | 各 dataset config 的 `ann_file`（绝对路径） |
| SentencePiece 词表 | `/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/` | `configs/_base_/models/*.py` 的 `model_spm_dir` |
| babble 噪声 | `/public2/yijun-qian/AutoAVSR_Replication/datamodule/babble_noise.wav` | dataset config 的 `noise_path` |
| 训练输出 | `/public2/yijun-qian/AutoAVSR_Replication/work_dirs/<exp>` | 各 config 的 `work_dir` |

```bash
cd /public2/yijun-qian/AutoAVSR_Replication

# 打印配置解析后的绝对路径（不检查存在性，纯确认）
python tools/check_paths.py configs/vsr/vsr_lrs3_23h.py

# 真实数据体检（--check-files 才会去核对文件）
python tools/check_labels.py \
    --ann-file /public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv \
    --data-root /public/dataset/LRS3_preprocessed --check-files
```

`check_paths.py` 的输出分四种状态，**只有 MISSING 会阻塞训练**：

| 状态 | 含义 | 要做什么 |
|---|---|---|
| `OK` | 文件存在 | — |
| `AUTO` | `work_dir` 这类运行时才创建的目录 | 忽略 |
| `TODO` | 流程上还差一步 | 按"说明"列做：拷 `spm/`、生成 23 h 子集（`limit_length.py`）、拷噪声 |
| `MISSING` | 必需文件不存在，训练会直接报错 | `data_root` → 检查挂载；`ann_file` → `ls labels/` 看真实文件名，改 `ann_file`/`label_dir` |

> 常见情况：报 "4 条不存在" 往往是 **`_0to100.csv`（还没做 23 h 子集）+ `spm` 两个文件 + `work_dir`**，
> 前三条按上面的 TODO 做掉，`work_dir` 忽略即可。

**「官方仓库」= 论文作者的代码，不是本仓库**

- 地址：https://github.com/mpc001/auto_avsr （Apache-2.0，Imperial College London）
- 我们要从里面拿**两样东西**：`spm/unigram/`（SentencePiece 5000 词表，2 个文件）
  和 `datamodule/babble_noise.wav`（15 MB，训练加噪 / 表 5 用）。
- `main` 和 `v1.0.0` **都行**：这两个文件在两个版本里一致（我们核对过）。

```bash
# 1) clone 官方仓库（只取最近一次提交，快）
cd /public2/yijun-qian
git clone --depth 1 https://github.com/mpc001/auto_avsr.git auto_avsr_official

# 2) 拷 spm（本仓库不附带；config 里写死的是 AutoAVSR_Replication/spm/unigram）
cp -r /public2/yijun-qian/auto_avsr_official/spm \
      /public2/yijun-qian/AutoAVSR_Replication/spm

# 3) 拷 babble 噪声
mkdir -p /public2/yijun-qian/AutoAVSR_Replication/datamodule
cp /public2/yijun-qian/auto_avsr_official/datamodule/babble_noise.wav \
   /public2/yijun-qian/AutoAVSR_Replication/datamodule/

# 4) 确认（应该看到 unigram5000.model / unigram5000_units.txt，以及 15 MB 的 wav）
ls -lh /public2/yijun-qian/AutoAVSR_Replication/spm/unigram/
ls -lh /public2/yijun-qian/AutoAVSR_Replication/datamodule/
```

> ‼️ 别和本仓库的 `autoavsr/` 包混淆：`autoavsr/` 是我们自己实现的模型/数据代码，
> `auto_avsr_official/`（上面 clone 的）是**官方参考实现**，只用来拷词表和噪声。
> 官方仓库里的 `datamodule/`、`train.py` 我们不用（T1 用官方 ckpt 时才需要它）。
>
> 服务器不能上 GitHub 时：本地下载
> `https://codeload.github.com/mpc001/auto_avsr/zip/refs/heads/main`
> 再 `scp` 上去解压，拷同样两个路径即可。

> 没有 `babble_noise.wav` 也能训练（`AddNoise` 会警告并跳过加噪），但表 5 复现需要它。
> `spm/` 则必须有：训练时要把 CSV 里的 token id 还原成文本算 WER。

⚠️ label 必须在 `<data_root>/labels/`。如果实测不在这个位置，改 config 里的 `label_dir`，
或直接覆盖：
`--cfg-options train_dataloader.dataset.ann_file=/绝对路径/xxx.csv val_dataloader.dataset.ann_file=... test_dataloader.dataset.ann_file=...`

### 4.2 23 h 子集（T2）

> 本机的情况：原始 label 的词表与 `spm/unigram` 不匹配（id 到 5047），且数据集只读。
> 所以 23 h 子集和重编码用**同一条命令**完成，产物写到仓库的 `data/labels/`：

```bash
cd /public2/yijun-qian/AutoAVSR_Replication

# 训练集：只保留 <=100 帧（4 s）的片段，并用官方 spm 重编码
python tools/build_labels_from_text.py \
    --data-root /public/dataset/LRS3_preprocessed \
    --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv \
    --max-frames 100 \
    --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels
# → data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv

# 测试集（WER 参考文本也必须用同一套词表）
python tools/build_labels_from_text.py \
    --data-root /public/dataset/LRS3_preprocessed \
    --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv \
    --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels
# → data/labels/lrs3_test_transcript_lengths_seg16s.csv
```

**配置里已经默认指向这两个文件**，所以重建完直接训练即可（不需要 `--cfg-options`）：

```bash
python tools/train.py configs/vsr/vsr_lrs3_23h.py
```

体检（可选）：

```bash
python tools/check_labels.py \
    --ann-file /public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv \
    --data-root /public/dataset/LRS3_preprocessed --check-files
```

（如果要重新预处理或做"先筛后处理"，见指南 §3.2–§3.4；本机已经预处理完。）

### 4.2.1 label 的 token id 与 spm 词表不匹配怎么办

`label csv` 第 4 段必须是用**同一套** `spm/unigram` 编码的 id（官方 5002 = blank + 5000 + eos）。
如果数据是别人预处理的、用了另一套分词器，id 会超出 0–5001，表现为：

- `check_train.py` 打印 `token id 范围: [2, 5047]` 并报 `token id >= vocab_size`；
- 或训练时 `CUDA error: device-side assert triggered`（`srcIndex < srcSelectDimSize`）。

先扫一遍确认（不需要 GPU）：

```bash
python - <<'PY'
p = '/public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv'
lo, hi, bad = 10**9, -1, 0
for line in open(p):
    ids = [int(x) for x in line.strip().split(',')[3].split()]
    if ids:
        lo, hi = min(lo, min(ids)), max(hi, max(ids))
        bad += any(x < 0 or x > 5001 for x in ids)
print('id range', lo, hi, 'bad lines', bad)
PY
```

**数据集只读也能修**：用数据里的 `lrs3_text_seg16s/*.txt` 重新编码，把新 csv 写到**仓库目录**
（`AutoAVSR_Replication/data/labels`，已在 .gitignore）。`configs/_base_/datasets/*.py` 里的
`label_root` 已经指向这个目录，所以训练时不用再传 `--cfg-options`；视频/音频仍从只读的 `data_root` 读。

```bash
cd /public2/yijun-qian/AutoAVSR_Replication

# 训练集：顺带筛出 23 h（<=100 帧 = 4 s）
python tools/build_labels_from_text.py \
    --data-root /public/dataset/LRS3_preprocessed \
    --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv \
    --max-frames 100 \
    --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels

# 测试集（WER 的参考文本也要用同一套词表还原）
python tools/build_labels_from_text.py \
    --data-root /public/dataset/LRS3_preprocessed \
    --src-csv /public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv \
    --out-dir /public2/yijun-qian/AutoAVSR_Replication/data/labels
```

产物：

```
data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv   # 23 h 子集，id 已重编码
data/labels/lrs3_test_transcript_lengths_seg16s.csv           # 测试集，id 已重编码
```

工具结束时会打印 `token id 最大值`（应 ≤ 5001）和 `缺 text 文件` 数。重建完直接训练
（配置里的 `label_root` 已指向 `data/labels`；`tools/train.py` 启动时也会打印实际使用的三个 `ann_file`）：

```bash
python tools/train.py configs/vsr/vsr_lrs3_23h.py
```

> 换机器/换仓库路径时，改 `configs/_base_/datasets/*.py` 的 `label_root`（一处）即可；
> `data_root` 不用动。也可临时 `--cfg-options train_dataloader.dataset.ann_file=<绝对路径>` 覆盖。

如果重建后 `token id 最大值` 仍 > 5001，或者 `缺 text 文件` 很多，说明 text 目录和 video 目录不是一一镜像，
把工具最后几行输出贴出来再调。

### 4.3 训练

先做一次「不开始长跑」的自检（读一批真实数据 → 前向 + 反向 → 打印 loss / 峰值显存 / 耗时）：

```bash
cd /public2/yijun-qian/AutoAVSR_Replication
python tools/check_train.py configs/vsr/vsr_lrs3_23h.py
# 期望最后一行: ✅ 数据 / 模型 / loss / 显存 都正常，可以开始训练
```

再正式训练：

```bash
python tools/train.py configs/vsr/vsr_lrs3_23h.py   # → work_dirs/vsr_lrs3_23h
python tools/train.py configs/asr/asr_lrs3_23h.py   # → work_dirs/asr_lrs3_23h
```

`--work-dir` 可覆盖 config 里的默认值。训练结束自动把最后 10 个 epoch 平均成
`model_avg_10.pth`（对应官方 `ensemble()`，但 `--max-epochs < 10` 也不会崩）。

### 4.4 评测

```bash
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_test.tsv

# 表 5 的 babble 列：用专门配置，改文件里的 noise_snr
python tools/test.py configs/avsr/avsr_lrs3_noise.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/avsr_lrs3/model_avg_10.pth
```

> 也可以 `--cfg-options` 改噪声档位，注意下标：AVSR 的 AddNoise 在
> `test_dataloader.dataset.pipeline.7`，ASR 在 `.1`。

`wer` 在日志里（`test/wer`），逐句对照看 `--dump-file` 的 tsv。

### 4.5 单条推理

```bash
python tools/demo.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --video /public/dataset/LRS3_preprocessed/lrs3/lrs3_video_seg16s/<talk>/<clip>.mp4
```

输入必须是**已裁嘴的 96×96 片段**（本仓库不做人脸检测/对齐，那部分走官方
`preparation/`；原始视频请先裁嘴）。

### 4.6 后台长跑：本地关机 / 关掉软件也不中断

训练进程在**服务器**上，本地关机不影响它；前提是它没有挂在你当前的 SSH/终端会话上
（SSH 断开时子进程会收到 SIGHUP 被杀）。三选一：

**A. tmux（最省事，推荐）**

```bash
ssh <你的账号>@<服务器>
cd /public2/yijun-qian/AutoAVSR_Replication
tmux new -s avsr
python -u tools/train.py configs/vsr/vsr_lrs3_23h.py 2>&1 | tee -a logs/vsr_23h.log
# 断开：Ctrl-B 然后按 D；下次回来：tmux attach -t avsr
```

**B. 一行脚本（自动 tmux；没 tmux 就 setsid+nohup）**

```bash
cd /public2/yijun-qian/AutoAVSR_Replication
bash tools/run_bg.sh configs/vsr/vsr_lrs3_23h.py vsr_23h
# 日志: logs/vsr_23h_<时间>.log
# 看输出: tmux attach -t avsr_vsr_23h（断开 Ctrl-B 再按 D）
```

**C. 纯 nohup（没有 tmux 时）**

```bash
cd /public2/yijun-qian/AutoAVSR_Replication
mkdir -p logs
nohup python -u tools/train.py configs/vsr/vsr_lrs3_23h.py \
    > logs/vsr_23h.log 2>&1 < /dev/null &
echo $! > logs/vsr_23h.pid
```

有 Slurm 的集群直接用 `srun` / `sbatch`（`--gres=gpu:1`）更稳；我们的代码**不依赖**
`SLURM_JOB_ID`（官方 main 才需要）。

**断了怎么续**：`CheckpointHook(save_last=True)` 每 epoch 会更新
`<work_dir>/last_checkpoint`，所以：

```bash
python -u tools/train.py configs/vsr/vsr_lrs3_23h.py --resume
# 或指定 ckpt：--resume /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/epoch_30.pth
# 只加载权重、不恢复 optimizer/epoch：--load-from <ckpt>
```

注意：
- `--resume` 要求 `--work-dir`（或 config 里的 `work_dir`）指向上次那次；
- `max_epochs` 保持一致，否则 LR 曲线会按新的总步数重算；
- resume 会新开一个 timestamp 日志目录，TensorBoard 里是新 run（从上次 epoch 继续）。

**看状态**

```bash
tmux ls                     # 有哪些会话
tail -f logs/vsr_23h_*.log  # 实时日志
nvidia-smi                  # 显存/占用
ps -ef | grep "tools/train.py" | grep -v grep
```

TensorBoard 也可以放后台：
`tmux new -d -s tb "tensorboard --logdir /public2/yijun-qian/AutoAVSR_Replication/work_dirs --port 6006 --bind_all"`。

⚠️ 别把训练直接挂在这个软件/IDE 的终端里跑；也别在同一个 `work_dir` 里同时起两个进程
（会互相覆盖 ckpt 和 `last_checkpoint`）。

---

## 5. 可视化（TensorBoard）

训练/验证/测试曲线会**自动**写进 TensorBoard（同时留一份 json 在 `vis_data`），
不需要改任何训练代码——mmengine 的 `LoggerHook` 本来就会把 scalars 转发给
`runner.visualizer`，本仓库只是把 `TensorboardVisBackend` 注册进配置。

### 5.1 启动

```bash
# 服务器上（--bind_all 便于非本机访问；只开 SSH 也行，见下）
tensorboard --logdir /public2/yijun-qian/AutoAVSR_Replication/work_dirs --port 6006 --bind_all
```

本地浏览器打开 `http://<server>:6006`；如果服务器只开放了 SSH，就做端口转发：

```bash
ssh -L 6006:localhost:6006 user@server
# 然后本地浏览器打开 http://localhost:6006
```

事件文件位置：`<work_dir>/<timestamp>/vis_data/events.out.tfevents.*`
（mmengine 每次 run 会新建一个 timestamp 子目录，所以同一个 `work_dir` 里跑多次
也能在 TensorBoard 里分开比较；训练启动时 `tools/train.py` 会打印具体路径。）

### 5.2 有哪些曲线

| tag | 含义 | 写入频率 |
|---|---|---|
| `loss` / `loss_ctc` / `loss_att` | 总 loss / CTC / attention | 每 `logger.interval` 个 iter（默认 20） |
| `decoder_acc` | 教师强制 token 准确率 | 同上 |
| `lr` | 当前学习率（用来确认 warmup 5 epoch + cosine 有没有生效） | 同上 |
| `grad_norm` | 梯度范数（配合 `clip_grad=10` 看有没有一直爆） | 同上 |
| `memory` | **峰值显存 MB**（`nvidia-smi` 之外的第二份证据） | 同上 |
| `time` / `data_time` | 迭代耗时 / 取数耗时（判断 IO 瓶颈） | 同上 |
| `val/loss`、`val/loss_ctc`、`val/loss_att`、`val/decoder_acc` | 每 epoch 验证集（只算 loss，不做 beam search） | 每 epoch |
| `test/wer`、`test/num_utts` | 测试集 WER（需按 5.3 指到训练那次 run） | 测试结束时 |

> 注意：训练曲线**没有** `train/` 前缀（mmengine 对 train 不加前缀），val/test 才有。
> 表中数值是 `log_processor.window_size=50` 的滑动平均，TensorBoard 里还能再拉平滑。

### 5.3 把测试结果写进训练那次 run

`tools/test.py` 默认会在 `work_dir` 下新建一个 timestamp 目录（等于新开一个 run）。
想让 `test/wer` 和训练曲线画在一起：

```bash
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --tensorboard-dir /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/20261203_101500/vis_data
```

`test/wer` 会写在 `step = train_cfg.max_epochs`（训练末尾）。

> 为什么需要这个参数：mmengine 0.10 的 `LoggerHook.after_test_epoch` 只 dump json、
> 不调用 `visualizer.add_scalars`（val 会调用），所以 test 指标默认进不了
> TensorBoard。本仓库用 `autoavsr/engine/hooks.py::TestScalarHook` 补上了这一步。

### 5.4 不开网页也能查日志

```bash
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/work_dirs   # 所有 run
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/work_dirs --tag loss
```

输出每个 run 的 tag、点数、最后一个值——ssh 到服务器上快速确认"训练有没有在跑、
loss 有没有降"很方便。

### 5.5 调粒度 / 关掉

- 写点频率：`default_hooks.logger.interval`（默认 20 iter）。调到 1 得到每步曲线，文件会变大。
- 平滑窗口：`log_processor.window_size`（默认 50）。
- 不想用 TB：删掉 `configs/_base_/default_runtime.py` 里 `TensorboardVisBackend` 那一行，
  `tensorboard` 也可以不装（其余代码不受影响）。

---

## 6. 关键配置项速查

| 配置 | 含义 | 官方对应 |
|---|---|---|
| `train/val/test_dataloader.dataset.data_root` | 预处理数据根目录 | `/public/dataset/LRS3_preprocessed` |
| `...dataset.ann_file` | label 文件（相对 data_root） | `labels/lrs3_train_transcript_lengths_seg16s[_0to100].csv` |
| `work_dir` | 输出目录（ckpt / TB / log） | `/public2/yijun-qian/AutoAVSR_Replication/work_dirs/<exp>` |
| `train_dataloader.batch_sampler.max_frames` | 一个 batch 的总帧数 | `--max-frames`（1600 / v1 1800） |
| `optim_wrapper.optimizer.lr` | 峰值学习率 | 23 h 用 2e-4，438 h 用 1e-3 |
| `optim_wrapper.optimizer.weight_decay` | 0.03（代码口径） | 官方 main 代码 0.03 / README 0.05 |
| `optim_wrapper.clip_grad.max_norm` | 10.0 | main 10.0 / v1.0.0 5.0 |
| `param_scheduler[*]._scale='epoch'` | begin/end 按 epoch 写，train.py 换算成 iteration | 官方按 step 的 warmup+cosine |
| `model.head.ctc_weight` | 0.1（loss = 0.9 att + 0.1 ctc） | 一致 |
| `model.decode.ctc_weight` | 0.1（解码融合权重） | 一致 |
| `model.decode.beam_size` | 40 | 一致 |
| `model.decode.min_len` | 最短输出（默认 0；smoke 用 2） | 官方无此参数 |
| `model.visual_encoder.num_blocks` 等 | 12 层 / 768 / 3072 / 12 heads / k31 | 一致 |
| `val_evaluator` | `LossMetric`（只算 teacher-forced loss） | 官方 val 也只算 loss |

想开 AMP：把 `optim_wrapper` 换成

```python
optim_wrapper = dict(type='AmpOptimWrapper', loss_scale='dynamic',
                     optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.03),
                     clip_grad=dict(max_norm=10.0))
```

（数字会和官方 fp32 不同源，只能做趋势对比——指南 §8。）

---

## 7. 与官方实现的差异（务必知道）

1. **权重不互通**：官方 `state_dict` 的 key 是 espnet 命名（`encoder.encoders.*`、
   `frontend.frontend3D.*`），本仓库是等价但独立实现的命名。**不能用本仓库评官方
   ckpt，也不能把官方 ckpt 灌进本仓库**。T1 请走官方仓库（指南 §6）。
2. **解码是两段式**：官方 `BatchBeamSearch` 是 CTC/attention **逐步联合**剪枝；本仓库
   是 attention beam(40) 生成候选 + CTC 前缀概率**末尾重打分**（`0.9*att + 0.1*ctc`）。
   beam、权重、无 LM、`length_bonus=0` 与官方一致，但在训练不充分时更容易出现
   长重复/空串（所以 smoke 配置给了 `min_len`）。同一模型上 WER 可能有 0.1–0.5 的差异。
3. **没有 LM**：与官方**代码**一致；但论文的 VSR 数字用了外部 LM（指南 §1），所以
   本仓库训出来的 VSR 与论文 19.1 不可直接比。
4. **没有水平翻转**：官方 released 代码也没有（指南 §5.1 坑 8）。
5. **验证集只算 loss**：`val_step` 不做 beam search，和官方 `loss_val` 口径一致；
   解码只在 test 阶段做。
6. **ckpt 平均放在 hook 里**：官方在 `train.py` 末尾 `ensemble()`，`--max-epochs<10`
   会去找 `epoch=-5.ckpt` 直接崩；这里取"实际存在的最后 K 个"，K < top_k 也不会崩。
7. **CTC loss 的 reduce 方式**：`sum(loss) / sum(target_lengths)`，与官方
   `CTC(..., reduce=True)` 一致；attention loss 用 label smoothing 0.1、按 batch
   归一化（官方 `normalize_length=False`）。
8. **Conformer conv 模块**用 `LayerNorm`（`norm='layer_norm'`，与 espnet 默认一致）；
   如需 BatchNorm 可传 `norm='batch_norm'`。
9. **未实现**（有意不做）：官方 ckpt 加载、LM/WFST 重打分、多卡 DDP、VoxCeleb2/
   AVSpeech 自动标注链路（指南里已标为 T4/T5，单卡不做）。

---

## 8. 与复现指南的对应关系

| 指南 | 本仓库 |
|---|---|
| §3.2 预处理 / §3.4 23 h 子集 | 官方 `preparation/` + `tools/filter_by_duration.py`、`tools/limit_length.py`、`tools/merge_labels.py` |
| §3.3 产物结构与 CSV 格式 | `autoavsr/datasets/lrs3.py`（严格 4 段、无表头） |
| §4 模型架构 | `autoavsr/models/**`（250 M 同构实现） |
| §5.1 增广与超参 | `configs/_base_/datasets/*`、`configs/_base_/schedules/*` |
| §5.2 单卡训练命令 | `tools/train.py` + `configs/vsr/vsr_lrs3_23h.py` |
| §5.4 ckpt 与磁盘 | `AverageCheckpointsHook`（每实验 ≈30–35 GB，`max_keep_ckpts=10`） |
| §6 评测 / WER 口径 | `tools/test.py` + `WERMetric`（只 lower+split，无归一化） |
| §7 验收标准 | `tools/check_labels.py`、`LossMetric`、`nvidia-smi` 快照（外部） |
| §8 显存/吞吐 | `max_frames` + `ByFrameCountBatchSampler`；峰值显存用 `nvidia-smi -l 1` 观测 |
| §9 坑清单 | 大部分已内建规避：weights_only、缺 wandb、ckpt 平均崩、UTF-8 csv、-1 padding |

---

## 9. 常见问题

| 现象 | 处理 |
|---|---|
| `Could not load libtorchcodec` / 读 mp4 失败 | 装 `av`（老 torchvision）或 `torchcodec`+系统 ffmpeg；详见 `autoavsr/datasets/readers.py::MP4Reader` 的报错提示 |
| `找不到 label 文件` | 先按指南 §3.2 预处理，或 `tools/make_dummy_data.py` |
| `label csv 是空的` | 预处理没真正产出片段：LRS3 的 `.txt` 必须是 `Text:/Conf:/WORD START END ASDSCORE` 格式（指南 §3.2） |
| OOM | 降 `max_frames`（1200→800），或换 `AmpOptimWrapper`，并记录 |
| `weight is not in the model` | 配置的层数/维度/vocab_size 与训练时不一致；或误用了官方 ckpt |
| 训练很慢、GPU 利用率低 | `num_workers` 从 10 调到 16–32（放本地 NVMe），或减小时长排序的 bucket 抖动 |
| `LossMetric` 没输出 | 检查 `val_dataloader` 是否指到存在的 csv；`val_cfg=dict()` 是否被删 |
| 本地电脑关掉，训练会停吗 | 不会——只要进程跑在服务器的 tmux/nohup/Slurm 里（见 §4.6）；直接 SSH 前台跑、或者挂在本软件的终端里才会被 SIGHUP 杀掉 |
| `--resume` 报 `UnpicklingError: Weights only load failed` | 已内建 `enable_legacy_torch_load()`；确认用的是 `tools/train.py` 入口（它会自动降级 `torch.load`） |
| `[resume] 找不到 last_checkpoint` | `--work-dir` 没指向上次训练目录；用 `--resume <epoch_x.pth>` 显式指定 |
| `check_paths` 报几条不存在 | 看"状态"列：`AUTO`（work_dir）忽略；`TODO` 按说明做（拷 spm / 生成 0to100 / 拷噪声）；`MISSING`（data_root、ann_file）才是硬错误 |
| `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | PyAV **19.0.0（2026-09-29）删除了** `av.open(metadata_errors=...)`，而 torchvision（≤0.21）的 `read_video` 还在传。本仓库 `readers.py` 已自动兼容（丢弃该参数）+ PyAV 直解兜底；想彻底避开：`pip install "av<19"` |
| 读 mp4 报 `Could not load libtorchcodec` | torchvision 新版本改走 torchcodec：`pip install torchcodec` + 系统 ffmpeg；或用 `pip install "av<19"` 走 PyAV 路径 |
| `CUDA error: device-side assert triggered`（紧跟 `srcIndex < srcSelectDimSize`，报错点却落在 `torch.tril` 之类） | CUDA 的 assert 是**异步**的：真正出错的是前面某次 index 越界，最常见是 label 的 token id ≥ `vocab_size`（embedding / CTC gather）。用 `CUDA_LAUNCH_BLOCKING=1` 或 `--device cpu` 复跑定位；本仓库已在 dataset 加载时校验 token id 并直接报出**行号 + 越界值**。修法见 §4.2.1（重建 label） |
| `token id ... >= vocab_size` / label id 到 5047 | 数据是用别的 SPM 编码的；用 `tools/build_labels_from_text.py` 以官方 `spm/unigram` 重建（§4.2.1），或换回原分词器 |

---

## 10. 已验证

- `pytest tests/test_smoke.py`：18 passed（CPU，~4 s）。
- `make_dummy_data` → `train`（VSR 2 epoch / ASR 40 epoch）→ `test`（beam 解码 + WER）
  → `demo`（单条）全链路在 Windows + CPU、torch 2.11 + mmengine 0.10.7 跑通；
  ASR smoke 训练 loss 22→7、`decoder_acc` 0.93、训练集 WER 46%。
- **参数量对齐论文**（`tools/check_model.py`）：

  | 模型 | frontend | encoder | decoder | total | 论文 |
  |---|---|---|---|---|---|
  | VSR | 11.2 M | 170.5 M | 64.4 M | **250.3 M** | 11.2 / 170.9 / 64.5 / 250.4 |
  | ASR | 3.8 M | 170.5 M | 64.4 M | **242.9 M** | 3.9 / 170.9 / 64.5 / 243.1 |
  | AVSR | 11.2 M | 340.9 M（两套） | 64.4 M | **443.9 M** | — |

  差 0.1–0.2 M，属于实现细节（位置编码 buffer、CTC 层 bias 等）。
- 真实 LRS3 的数字需要你在服务器上跑；代码里没有硬编码路径，`data_root`/`ann_file`
  全部走配置。
- **TensorBoard 落盘已验证**：smoke 训练后 `tools/inspect_tensorboard.py` 能列出
  18 条曲线（`loss/loss_ctc/loss_att/decoder_acc/lr/grad_norm/memory/time/data_time`
  + `val/*` + `test/wer/test/num_utts`）；`test/wer` 通过 `--tensorboard-dir` 写入
  训练那次 run 的 `vis_data`。另外实测 `tensorboard --logdir work_dirs` 启动后
  `/data/runs` 能列出该 run（HTTP 200）。
- **断点续训已验证**：smoke 跑完 2 epoch 后 `last_checkpoint` 指向 `epoch_2.pth`，
  `--resume --cfg-options train_cfg.max_epochs=4` 从 `epoch=2 / iter=8` 继续跑完 3、4。
- **训练前自检工具**：`tools/check_train.py` 在 dummy 数据和真实配置上都能跑通
  （读一个 batch → loss 有限 → 反向 → 打印峰值显存），失败时会停在具体阶段
  （dataset / model / data / loss），便于逐条排查。
