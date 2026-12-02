# Auto-AVSR 复现指南（Ma et al., ICASSP 2023）

> 论文：*Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*（Imperial College London / Meta AI）
> 本地 PDF：`D:\DPKW算法组\Ma 等 - 2023 - Auto-AVSR Audio-Visual Speech Recognition with Automatic Labels.pdf`
> 官方代码：https://github.com/mpc001/auto_avsr （Apache-2.0）
> 基准数据：LRS3-TED（主），指标 WER(%)
> **硬件前提：单张 RTX 4090（24 GB）**；同机 2080 Ti（11 GB）只做单条推理/小样本调试，不参与训练、不与 4090 组 DDP
> 本文档版本：**rev2（2026-12-01）**，逐条核对 `main@182b628`、`v1.0.0@30951b5` 源码与论文 PDF 后修订；改了哪些、依据是什么见 §12

标记约定：`✅` 已核实（论文原文或仓库源码/README 逐条比对）｜`⚠️` 论文与代码不一致 / 有坑｜`❓` 官方未给，需自己定并记录

---

## 0. 单卡 4090 实际能复现到哪一档

这篇论文的复现门槛不在模型（250 M 参数，24 GB 卡装得下），而在**数据量和卡数**：Stage 1 要用 ASR 给约 **2630 h**（VoxCeleb2 1307 h + AVSpeech 1323 h，论文摘要口径"2000+ h"）无标注数据打标签，Stage 2 原始实验按仓库默认是 `num_nodes=4, gpus=8`（32 卡）、3448 h、75 epoch。

单卡 4090 能做的是三件事：**代码跑通 → 用官方权重把数字对上 → 小规模从头训一次把训练管线验证掉**。按这个口径分档：

| 档 | 做什么 | 单卡 4090 可行性 | 耗时（粗估） | 验收标准 |
|---|---|---|---|---|
| **T0 环境核验** | 建两个环境（main / v1.0.0），加载官方 ckpt，`demo.py` 跑一条视频 | ✅ 可行 | 半天–1 天（装环境为主） | 能出转写，词基本正确 |
| **T1 指标核验（★最该做）** | 官方 ckpt 在 LRS3 test 全集（1,321 段）上 `eval.py` | ✅ 可行（纯推理） | 环境装好后 1–3 h | main zoo：VSR **20.3**、ASR **2.0 / 1.0**；v1.0.0 zoo：VSR **20.3**、AVSR **0.93**、ASR **0.99–2.04**。与 **README 报数**偏差 ≤0.5 绝对 |
| **T1b 噪声鲁棒（可选加分）** | v1.0.0 的 AVSR + 3448 h ASR ckpt，按 `decode.snr_target` 各评一次 | ✅ 可行（纯推理，最省事） | 数小时 | 表 5 的 **babble 列**：SNR 越低，AV 相对 A 的优势越大（−7.5 dB：A 8.3 vs AV 5.6） |
| **T2 训练管线核验** | 23 h 子集（≤4 s 语句）从头训 VSR | ✅ 可行，**显存是唯一约束**；可先跑 10 epoch | 75 epoch ≈ 1–1.5 天；10 epoch 几小时 | 短跑：CTC loss 单调降、`decoder_acc` 上升；跑满 75 epoch：WER 落 93–97（**没有 LRW 预训练，比官方差很正常**） |

### 0.1 先定"版本 × 权重 × label"三件套（最容易做错的一步）

**权重和代码版本强绑定，不能混用**：v1.0.0 的视觉前端在 `encoder.frontend` 里，main 是独立的 `frontend` + `proj_encoder` 模块，`state_dict` 的 key 都不一样，互灌会直接报 missing/unexpected keys。所以下载权重前先决定用哪个环境：

| 目标 | 代码版本 | 用哪个权重（哪个 zoo） | test label | README 报数 |
|---|---|---|---|---|
| VSR 20.3 | `main` | main zoo `vsr_trlrs2lrs3vox2avsp_base.pth`（3291 h，MD5 `49f77`） | `lrs3_test_transcript_lengths_seg16s.csv` | 20.3 |
| ASR 2.0 / 1.0 | `main` | main zoo `asr_trlrs3_base.pth`（2.0）/ `asr_trlrs3vox2_base.pth`（1.0） | 同上 | 2.0 / 1.0 |
| AVSR 0.93 | `v1.0.0` | v1 zoo `avsr_trlrwlrs2lrs3vox2avsp_base.pth`（3448 h，`6b3c5`） | `..._seg24s.csv`（传 seg16s 的也可，见 §3.2） | 0.93 |
| 表 5 的 A 基线 0.99 | `v1.0.0` | v1 zoo `asr_trlrwlrs2lrs3vox2avsp_base.pth`（3448 h，`dc759`） | 同上 | 0.99 |
| T2 23 h 训练 | `main` | 自己训（官方没放 LRW 预训练前端） | `..._seg16s.csv` | 对照 93.0（main）/96.6（v1） |

⚠️ 两个 zoo 的数字**不一样**，别按一个表验收另一个：438 h VSR 是 36.0（main）/36.7（v1），1759 h 是 24.6/25.0，ASR 是 2.0·1.0 / 2.04·1.07。完整的表见 §6。

### 已从本文档删除的内容（单卡 4090 做不到，不要再计划）

- ❌ **T3：23 h ckpt → 438 h 微调**。官方配方要 4–8 卡。单卡按 75 epoch 折算 ≈ 460 GPU 小时 ≈ **19–20 天**；中途被杀就拿不到 `model_avg_10.pth`（avg 在训练末尾才做），性价比几乎为零。
- ❌ **T4：自动标注链路**（VoxCeleb2 / AVSpeech 抽 100–300 h → 预处理 → whisper 打标签 → 混合训练）。要 2 卡 + 2–3 周，且 1300 h 级视频的预处理产物就有 260 GB/份，磁盘和 mp4 解码 IO 都撑不住。
- ❌ **T5：全量 3448 h**。≥8 卡 A100 + 3–4 TB 存储，直接引用官方数字。
- ❌ **多卡 DDP 配置**（`--num-nodes=4 --gpus=8`、`trainer.gpus=-1` 等）。异构机器上 2080 Ti 与 4090 的算力差一倍以上，同步训练每步都等最慢的那张卡，跑起来比单 4090 还慢。
- ❌ **教师 ASR 强弱对比**（论文表 1"教师强弱不影响标签质量"）。要下载 Conformer-Transducer / HuBERT / wav2vec2 多套教师权重并重跑 Stage 1，本质属于 T4，已删除。

**结论**：走 T0 →（T1 + T1b）→ T2。T1 是唯一能拿到"数字与官方对齐"硬证据的档，一定要做；T2 只用于证明"训练代码在单卡上跑得通、loss 与 WER 走向正确"，不必执着跑满 75 epoch。

---

## 1. 论文核心结论（只留单卡能对上的部分）

- LRS3（表 4，3448 h）：VSR **19.1%**、ASR **1.0%**、AVSR **0.9%**。⚠️ 这三个数**自己训不出来**（单卡没有 3448 h 数据也没有 32 卡），只能靠官方 ckpt 逼近；而且 README 报的 20.3 与论文 19.1 差 1.2 个点，主要原因是**论文的 VSR 结果接了外部 LM，而发布代码的 `eval.py` 是无 LM 解码**（论文 §3.3 脚注：visual-only 用了 166 M 字符训练的 transformer LM，ASR/AV-ASR 不用）。✅
- LRS2（可选补测，需另下 LRS2 test）：3448 h 档 VSR **14.6%**、ASR **1.5%**、AVSR **1.5%**（表 3）。⚠️ 表里另有 818 h 档 VSR **27.9%**（ASR 2.6%），别把 27.9 当成最终结果。
- 噪声鲁棒性（表 5，babble/pink/white，SNR 12.5 → −7.5 dB）：AV 在 −7.5 dB 时 5.6 / 16.2 / 24.2，A 单独是 8.3 / 56.8 / 88.9 → **AV 的优势随噪声变强而放大**。可用 v1.0.0 ckpt 纯推理验（见 T1b），但**仓库只有 babble 噪声文件**，pink/white 两列要自己加噪声样本（见 §6）。
- LRS3 数据规模（表 2）：818 h → 3448 h，VSR 33.0% → 19.1%，ASR 1.5% → 1.0%，单调降。这条要 3448 h 训练，单卡只引用不重跑。
- 已删除的结论：教师强弱不影响标签质量（表 1，V 19.0–19.8 / A 0.99–1.12）——需要多卡 + 千小时级数据，单卡无意义。

---

## 2. 仓库与版本选择（这一步最容易做错）

仓库有两个"状态"，代码不通用，**必须先定版本**：

| | `main` 分支（2025-01-06 精简版，HEAD `182b628`） | `v1.0.0` Release（tag → `30951b5`，提交日 2024-04-16） |
|---|---|---|
| 模态 | 只有 `audio` / `video`（`train.py`/`eval.py` 的 choices 写死，两处一致） | 评测：`audio` / `video` / `audiovisual`（AV 走 `lightning_av.py`）；⚠️ 训练按发布代码**跑不起来**，见下方说明 |
| 依赖 | `torch torchvision torchaudio pytorch-lightning sentencepiece av`（**不需要 fairseq**，espnet 已内联） | 需额外装 **fairseq**、`pytorch-lightning==1.5.10`、`hydra-core`、`ffmpeg<5`；python 3.8、torch 2.0.1 |
| 配置方式 | argparse | hydra（`data.modality=... exp_dir=...`） |
| 能跑 AVSR（A+V）吗 | ❌ 不能（README 原话："av-asr code and checkpoint can be found on the released version"） | ✅ 可以，且提供 `avsr_trlrwlrs2lrs3vox2avsp_base.pth`（3448 h，0.93%） |
| LRS3 分段默认 | **16 s**（`train.py`/`eval.py` 的 val/test 默认 `..._seg16s.csv`；`preparation` 默认 `--seg-duration 16`） | **24 s**（`configs/data/dataset/lrs3.yaml` 和 `preparation` 默认都是 24） |
| 梯度裁剪 / weight decay | 10.0 / 0.03 | **5.0** / 0.03 |
| **单卡 4090 上的用途** | **T0 / T2 的训练与 VSR·ASR 评测**（环境好装、代码干净） | **只用于评 AVSR 那一列（T0 demo + T1 的 0.93 + T1b）**——纯推理，单卡完全够 |

⚠️ **结论**：单卡场景下版本的意义变了——不是"要训练 AVSR 才用 v1.0.0"，而是"**要评测 AVSR 官方 ckpt 才用 v1.0.0**"。`main` 负责 T0/T2；如果只关心 VSR/ASR，v1.0.0 可以不装（省掉 fairseq 这个大坑）。

✅ **模态命名（评测侧）**：v1.0.0 的 `configs/data/default.yaml` 是 `modality: video`，`datamodule/av_dataset.py` 判 `"video"`、`demo.py` 判 `"video"`，所以**评测/demo 用 `data.modality=video` 是对的**。`eval.py` 里那句 `if cfg.data.modality in ["audio", "visual"]` 是死分支，但 `ModelModule` 在 `eval.py` 顶部已经 import，不影响 `video`。

⚠️ **但 v1.0.0 的训练脚本按发布代码是坏的（评测不受影响）**：`train.py` 顶部**没有** `from lightning import ModelModule`，只在 `if cfg.data.modality in ["audio","visual"]` 分支里 import。传 `data.modality=video` → `NameError: ModelModule`；传 `visual` → `AVDataset.__getitem__` 只认 `"video"`，返回 `None` 后 collate 崩。所以**v1.0.0 只用来评测 AVSR / 跑 demo，训练一律用 `main`**。

⚠️ **权重不能跨版本**：见 §0.1，两个版本的 `state_dict` key 不同，v1 权重不能灌进 main，反之亦然。

⚠️ **`demo.py` 只在 v1.0.0 里有**，`main` 没有（已实测 404）。main 上的单条推理走 `tutorials/`（`inference.ipynb` / `mouth_cropping.ipynb` / `feature_extraction.ipynb`）。

仓库结构（以 `main` 为例，v1.0.0 多出 `configs/`、`lightning_av.py`、`avg_ckpts.py`、`demo.py`）：

```
datamodule/          # 数据集 & 变换（A 的关键：transforms.py / av_dataset.py）
espnet/nets/         # 内联的 espnet：conformer encoder、transformer decoder、CTC
  pytorch_backend/frontend/resnet.py     # 3D-ResNet18 视觉前端
  pytorch_backend/frontend/resnet1d.py   # 1D-ResNet18 音频前端
  pytorch_backend/e2e_asr_conformer.py   # 组装：前端 → proj → encoder → ctc/decoder
preparation/         # 数据预处理：preprocess_lrs2lrs3.py / merge.py / limit_length.py
spm/unigram/         # SentencePiece 5000 词表
tutorials/  doc/     # 单条视频推理、特征提取等
train.py  eval.py  lightning.py  cosine.py  average_checkpoints.py
```

---

## 3. 数据集

### 3.1 需要哪几份（单卡只留 LRS3）

| 数据集 | 用途 | 规模 | 获取 |
|---|---|---|---|
| **LRS3-TED** | 主评测集 + 有标注训练数据 | **151,819 段 / 439 h**：pretrain 118,516 段(408 h)、trainval 31,982 段(30 h)、test 1,321 段(0.9 h) | 牛津/曼谷官网申请，**需签 BBC 数据协议**（邮件申请，1–2 周，越早办越好） |
| **LRS2-BBC**（可选） | 想补一个"官方 ckpt 在 LRS2 上的数字"（表 3）才需要，只用 test/val | 144,482 段 / 225 h：pretrain 96,318(195 h)、train 45,839(28 h)、val 1,082(0.6 h)、test 1,243(0.5 h) | 同上，需签协议 |

✅ 论文写的 LRS2 225 h 与四个子集之和（195+28+0.6+0.5 = 224.1 h）自洽，没有矛盾（旧版"只有 74 h"的说法是错的，已删）。

已删除：VoxCeleb2（1307 h 英文）、AVSpeech（1323 h 英文）——它们是 T4 自动标注链路的输入，单卡跑不动，也不再需要预处理。

### 3.2 预处理（三步：检测 → 对齐到 mean face → 裁嘴部 ROI）

官方 `preparation/README.md` 给的是 retinaface/mediapipe 两条路线，**强烈建议下载现成 landmarks 跳过检测**（检测环节最慢）：

| 文件 | 大小 | 地址 |
|---|---|---|
| `LRS3_landmarks.zip` | 18 GB | GoogleDrive `bit.ly/33rEsax` / 百度盘 `bit.ly/3rwQSph`（码 mi3c） |
| `LRS2_landmarks.zip`（可选） | 9 GB | GoogleDrive `bit.ly/3jSMMoz` / 百度盘 `bit.ly/3BuIwBB`（码 53rc） |

⚠️ 三个必踩的预处理坑（都已在源码里核实）：

1. **`main` 的 `preparation/preprocess_lrs2lrs3.py` 跑不起来**：第 94 行 `if args.gpu_type != "cuda" or "mps":` 永远为真（`False or "mps"` → `"mps"`），**任何参数都直接 raise ValueError**；而且 `--gpu_type` 是 `required=True`，不传就先报缺参数。→ **别用 main 的预处理脚本，用 v1.0.0 那一份**（没有 `--gpu_type` 这个参数，也没有这个 bug，输出目录/CSV 格式完全一致，main 能直接吃）。
2. **`merge.py` 有 `assert args.groups > 1`**：`--groups 1` 会直接 AssertionError。但 `--groups 1` 时 `preprocess` 已经把最终 CSV 写好了，**根本不需要 merge**。旧版指南里 test 集的 `merge.py --groups 1` 是错的。
3. **`preparation/requirements.txt` 不含检测器**：只有 `tqdm / opencv-python / ffmpeg-python / sentencepiece / scikit-image`。retinaface 要另装 `ibug.face_detection` + `ibug.face_alignment`（`preparation/tools/README.md`，需要 git-lfs 拉 >100 MB 权重，或用 README 里的压缩包链接）。
   ⚠️ **`--detector` 必须和 landmarks 的格式配套，不能随便选**：`detectors/retinaface/video_process.py` 用 68 点 + 嘴部点 48–68 裁剪，`detectors/mediapipe/video_process.py` 用 **4 点**（双眼/鼻/嘴中心）裁剪，两套代码不等价。官方的 `LRS3_landmarks.zip` 是 retinaface 的 68 点格式，所以**用现成 landmarks 就必须 `--detector retinaface`**；换成 mediapipe 会把 68 点当地 4 点用，裁出废图（而且不会报错，静默产出垃圾数据）。mediapipe 只在"没有 landmarks、自己从头检测"时才用，但那样产出的数据和官方 ckpt 不同源，T1 的 WER 可能对不上。
   ⚠️ 另外，即使给了 `--landmarks-dir`，`AVSRDataLoader` 构造时仍会实例化检测器，所以 retinaface 必须装成功（不只是 landmarks 到位就行）。

v1.0.0 的预处理命令（`cd preparation` 后再跑，或者直接给脚本路径也行）：

```bash
cd auto_avsr_v1/preparation
pip install -r requirements.txt
# 按 tools/README.md 装 retinaface：ibug.face_detection + ibug.face_alignment（需要 git-lfs）
# 用官方 landmarks 时 detector 必须写 retinaface（landmarks 是 68 点格式，见上面的坑 3）

# ① LRS3 测试集（只需要这一次；seg 用 16 还是 24 对 test 没有区别，见下面的说明）
python preprocess_lrs2lrs3.py \
  --data-dir  /data/raw/LRS3 \
  --landmarks-dir /data/landmarks/LRS3 \
  --detector retinaface \
  --root-dir /data/prep --dataset lrs3 --subset test \
  --seg-duration 16 --groups 1 --job-index 0     # groups=1 → 直接产出最终 csv，无需 merge

# ② LRS3 训练集（T2 用；只有真要跑 438 h 才这样全量跑，23 h 子集的做法见 §3.4）
for i in 0 1 2 3 4 5 6 7; do
  python preprocess_lrs2lrs3.py \
    --data-dir /data/raw/LRS3 --landmarks-dir /data/landmarks/LRS3 \
    --detector retinaface \
    --root-dir /data/prep --dataset lrs3 --subset train \
    --seg-duration 16 --groups 8 --job-index $i &
done
wait

# ③ 合并 8 个分片（只有 groups>1 才需要）
python merge.py --root-dir /data/prep --dataset lrs3 --subset train --seg-duration 16 --groups 8
```

⚠️ **seg16s / seg24s 的真实情况（旧版说法有误，已重写）**：`preprocess_lrs2lrs3.py` 里，路径父目录是 `trainval` / `test` / `main` 的片段**整条保存、不做切分**，只有 `pretrain` 的长片段才按 `--seg-duration` 切。所以：

- **test 集与 seg 无关**：seg16 和 seg24 产出的 mp4/wav 内容完全相同，只是目录名（`lrs3_video_seg16s` vs `lrs3_video_seg24s`）和文件名前缀不同，`input_length` 也一样。→ **test 只预处理一次就够**；v1.0.0 评 AVSR 时直接 `data.dataset.test_file=lrs3_test_transcript_lengths_seg16s.csv` 即可（必须显式传，否则它默认找 seg24s 会报文件不存在）。想用默认值就把 24 s 也跑一遍（多 ~1 GB、~20 分钟），纯属图省事。
- **训练集的差异只在 `pretrain` 里 >16 s 的长片段**（平均片段 12.4 s，所以只影响一部分）。这也是 main（16 s）与 v1.0.0（24 s）数字有零点几差别的原因之一，不必当成"不可比的错误"。
- ❓旧版"混用会让 WER 差 0.2–0.8"没有依据，已删。

⚠️ **`--data-dir` 的目录结构**：LRS3 原始目录必须是 `pretrain/<talk>/*.mp4`、`trainval/<talk>/*.mp4`、`test/<talk>/*.mp4`，且**每个 mp4 旁边有同名 `.txt`**。脚本对 `Text:` 头的处理是"取第一行 `[2:]`"（`preprocess_lrs2lrs3.py` 里 `text_line_list[2:]`），对 `pretrain` 走的是 `.txt` 里的 `WORD START END ASDSCORE` 对齐表。跑完**务必抽查**：如果 CSV 全部是空的，多半是 `.txt` 不是对齐格式（`split_file` 没匹配到表头）；如果每条都少第一个词，说明你的 `.txt` 首行格式和作者假设不同。SPM 分词 + 切分逻辑都依赖这些格式，标签错了后面全错。

⏱ **耗时（必须写进计划，旧版漏了）**：单进程（解码 224×224 → 对齐 → 裁 96×96 → 重编码 mp4 + 写 wav）大致 **100–300 帧/s**。LRS3 439 h ≈ 3950 万帧 → 单进程 **40–110 h**；`--groups N` 起 N 个进程近似线性（受 CPU/磁盘限制），16 进程约 **3–7 h**。test 集 0.9 h（≈8 万帧）单进程 **10–30 分钟**。❓ 以上都要实测校准，先拿 100 条片段测一次再估。

### 3.3 预处理产物结构（训练代码硬依赖，不能改）

```
/data/prep/
├── lrs3/lrs3_video_seg16s/xxx.mp4 + xxx.wav      # 96×96 RGB 嘴部视频(25 fps) + 16 kHz 单声道 wav，同名同目录
├── lrs3/lrs3_video_seg24s/...                     # 只在你想用 v1.0.0 默认配置时才需要（内容与 seg16s 等价）
├── lrs3/lrs3_text_seg16s/xxx.txt                  # 转写文本（可选，训练不用）
└── labels/
    ├── lrs3_train_transcript_lengths_seg16s.csv
    ├── lrs3_test_transcript_lengths_seg16s.csv
    └── lrs3_test_transcript_lengths_seg24s.csv    # 可选
```

⚠️ 存下来的是 **96×96 RGB**（`convert_gray=False`），灰度是训练时 `VideoTransform` 里的 `Grayscale()` 做的；模型实际输入是 `RandomCrop/CenterCrop(88)` 后的 **88×88 灰度**。

Label CSV **每行 4 个字段、逗号分隔、无表头**（`datamodule/av_dataset.py` 里 `split(",")` 严格 4 段）：

```
<dataset_name>,<rel_path>,<input_length>,<token_id 空格分隔>
lrs3,lrs3_video_seg16s/abc.mp4,312,45 216 887 12 ...
```

- `dataset_name` → 拼 `root_dir/dataset_name/rel_path`。
- `input_length`：**视频帧数**。音频模态训练时 CSV 里同样是帧数，代码在前向里把波形样本数 `//640` 换成帧（`e2e_asr_conformer.py` 的 `lengths = torch.div(lengths, 640, ...)`；`640 = 16 kHz ÷ 25 fps`）。
- `token_id`：SentencePiece(unigram 5000) 编码，用 `preparation/transforms.py` 的 `TextTransform.tokenize`（未知 token 会落到 `<unk>`）。
- `input_length` 还决定 batch 划分：`CustomBucketDataset` 有 `assert max_frames >= max_length`，所以 `--max-frames` 必须 ≥ 你数据里最长的片段（16 s 段最长 400 帧，24 s 段最长 600 帧）。

**存储粗估**：16 kHz/16-bit 单声道 wav ≈ **115 MB/h**，96×96 RGB h264 ≈ 60–90 MB/h，合计 **≈ 20 GB / 100 h**。LRS3 439 h ≈ **90 GB**；加 18 GB landmarks、原始数据（几十~上百 GB，解压后可删）、每次训练 30+ GB ckpt，**盘上建议预留 ≥ 400 GB**。❓ 实测校准后写进记录。

### 3.4 只做 23 h 子集：别预处理 438 h（新增，省 1–2 天）

官方 23 h 子集 = LRS3 训练集里**时长 ≤4 s**（≤100 帧）的片段。旧版流程是"先全量预处理 438 h，再用 `limit_length.py` 按 `input_length ≤ 100` 过滤"——单卡没必要为 23 h 付 438 h 的预处理代价。

正确做法：**先在原始数据上按时长筛，只预处理筛出来的片段**。因为 ≤4 s < 16 s，这些片段不会被切分，`split_file` 走"单段"分支，帧数就是整条视频的帧数，和官方全量流程产出的完全一致。

```bash
# 1) 只挑 ≤4 s 的片段，硬链接成镜像目录（不占额外空间；目录名 pretrain/trainval 必须保留）
find /data/raw/LRS3/pretrain /data/raw/LRS3/trainval -name '*.mp4' -print0 \
| xargs -0 -P 16 -I{} bash -c '
    d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "{}") || exit 0
    awk -v d="$d" "BEGIN{exit !(d<=4.0)}" || exit 0
    rel=${1#/data/raw/LRS3/}
    mkdir -p "/data/raw23/$(dirname "$rel")"
    ln -f "$1" "/data/raw23/$rel"
    ln -f "${1%.mp4}.txt" "/data/raw23/${rel%.mp4}.txt"
  ' _ {}

# 2) 只对 /data/raw23 跑预处理（4 个进程，约 2–4 h）
for i in 0 1 2 3; do
  python preprocess_lrs2lrs3.py --data-dir /data/raw23 --landmarks-dir /data/landmarks/LRS3 \
    --detector retinaface --root-dir /data/prep --dataset lrs3 --subset train \
    --seg-duration 16 --groups 4 --job-index $i &
done
wait
python merge.py --root-dir /data/prep --dataset lrs3 --subset train --seg-duration 16 --groups 4
# merge.py 会打印段数与总小时数，确认 ≈23 h 再开训
```

产物直接就是 `lrs3_train_transcript_lengths_seg16s.csv`（内容只有这 23 h），不需要再跑 `limit_length.py`。⚠️ 注意 CSV 的名字不代表内容，**以 `merge.py` 打印的"total of XX.XX hours"为准**。

`limit_length.py` 仍然可用（官方原意），但要注意它是**在当前目录下**读写 `lrs3_train_transcript_lengths_seg{seg}s.csv` 和 `..._0to{max_length}.csv`：

```bash
cd /data/prep/labels
python /path/to/auto_avsr/preparation/limit_length.py --dataset lrs3 --seg-duration 16 --max-length 100
# 产出 lrs3_train_transcript_lengths_seg16s_0to100.csv（100 帧 = 4 s @25 fps），再把它喂给 --train-file
```

---

## 4. 模型架构（论文 §2.3 + 代码逐层核对）

```
视频 96×96 RGB, 25 fps ──►[训练时 Grayscale + RandomCrop(88)]
   ──► [3D-Conv(1→64; k=5×7×7; stride 1×2×2; pad 2×3×3) → BN3d → SiLU → MaxPool3d(1×3×3; stride 1×2×2)]
   ──► ResNet18 trunk [2,2,2,2]（512 维，帧级）
音频 16 kHz 波形 ──► [Conv1d(1→64, k=80, stride 4, pad 38) → BN → SiLU → 1D-ResNet18 [2,2,2,2]（512 维）→ AvgPool1d(20)]
        │                              │
        └────────── proj_encoder: Linear(512→768)（两个模态各一份） ──────────┘
                                   │
                     各 12× Conformer block（d=768, FFN=3072, heads=12, cnn_kernel=31）
                                   │
             AV 模型：concat 两个 encoder 输出（768+768=1536）
                      → MLPHead(1536 → 8192 → 768, BatchNorm)   ← 仅 audiovisual
                                   │
                     Transformer decoder（6 层, d=768, FFN=3072, heads=12）
                                   │
                ┌──────────────────┴──────────────────┐
            CTC 分支（projection 768→5002）      Attention 分支（label smoothing 0.1）
             loss = 0.9 * att + 0.1 * ctc
```

- 参数量（论文 §3.3）：ASR 前端 3.9 M、VSR 前端 11.2 M、Conformer 后端 170.9 M、Transformer 解码器 64.5 M、CTC 投影 3.9 M；**audio-only 243.1 M / visual-only 250.4 M**。单卡显存就是被这 250 M + `max_frames` 决定的（见 §8）。
  ⚠️ 论文那句 "243.1 M and 250.4 M for the audio- and visual-only models" 是分别对应 A 和 V；代码里 audio / visual 是两套 `E2E`，参数量以实测 `sum(p.numel())` 为准。
- 词表 5002 = `<blank>` + 5000 SentencePiece + `<eos>`（`<eos>` 兼作 sos）。
- 特征帧率：视觉与音频在各自编码器输出后**严格对齐 25 fps**（这正是 `input_length//640` 的来源：音频 Conv1d stride 4 × ResNet 8 × AvgPool 20 = 640 个采样点/帧）。
- ⚠️ **归一化**：视觉 `Normalize(0.421, 0.165)` 是**在 0–1 灰度上**做的（`/255` → crop → grayscale → normalize，顺序如此）；音频是逐语句 `layer_norm`，即 z-norm。
- ⚠️ 论文 §3.3 写 Conformer "16 attention heads"，代码是 **12 heads**（`attention_heads=12`，decoder 也 12）；以代码为准（你自己训也只能得到代码这套）。

---

## 5. 训练方法（单卡配置）

### 5.1 论文 vs 代码默认值（改超参前先看这张）

| 项 | 论文 | `main` 代码默认 | `v1.0.0` 默认 | 单卡 4090 怎么处理 |
|---|---|---|---|---|
| epoch | 75 | 75 | 75 | 一致；T2 可只跑 10（见 §5.2 的 ensemble 坑） |
| 优化器 | AdamW | AdamW(0.9, 0.98) | AdamW(0.9, 0.98) | 一致 |
| 峰值 lr | 1e-3 | 1e-3 | 1e-3 | 1e-3 是 32 卡 × 1800 帧的配方；**T2 用官方 23 h 从头训的 lr = 2e-4** |
| warmup | 5 epoch | 5 | 5 | 一致 |
| scheduler | cosine | `WarmupCosineScheduler`（按 step） | 同 | 一致 |
| batch | **1800 帧/卡**（global 32×1800） | **1600**（`--max-frames`） | **1800**（`data.max_frames`） | ⚠️ 单卡 global batch 只有 1×max_frames，比论文小 48 倍（1200 帧时）→ 语义变了，必须记录 |
| weight decay | 论文未写 | **0.03**（README 写 0.05） | **0.03**（`configs/optimizer/adamw.yaml`） | ⚠️ 代码 0.03、main README 0.05，按代码跑并记录 |
| CTC 权重 | 0.1 | 0.1 | 0.1 | 一致 |
| 梯度裁剪 | 未写 | **10.0** | **5.0**（`configs/trainer/train.yaml`） | 按各自版本默认，别抄错 |
| 精度 | 论文未写 | 32-bit（无 AMP） | 32-bit（`precision: 32`） | ❓ 想开 AMP 省显存：main 没有 `--precision` 参数，要改 `train.py` 里 `Trainer(...)`（1 行）；v1.0.0 可直接 `trainer.precision=16` |
| 分布式 | 4 机 × 8 卡 | `num_nodes=4, gpus=8` | `num_nodes=1, gpus=-1`(=全部卡) | ⚠️ **main 必须改成 `--num-nodes=1 --gpus=1`**，否则找不到卡 |
| ckpt | top-k 平均 | top-10 平均 → `model_avg_10.pth` | 同（`avg_ckpts.py`） | 一致，eval 必须用 avg 后的 |
| 解码 | CTC/Att 联合 + **VSR 接 LM** | beam 40, ctc_weight 0.1, 无 LM | 同 | ⚠️ 见 §6，无 LM 是 20.3 而非 19.1 的主要原因 |

数据增广（`datamodule/transforms.py`，两个版本**完全相同**）：

- 视觉（train）：`/255` → `RandomCrop(88)` → `Grayscale` → `AdaptiveTimeMask(10, 25)` → `Normalize(0.421, 0.165)`；时间掩码每 1 s 一个、最长 10 帧 = 0.4 s。**水平翻转在 released 代码里没有实现**（论文写了，⚠️ 两版都没有；建议不加、只在记录里注明）。
- 视觉（test）：`CenterCrop(88)`，无掩码。
- 音频（train）：`AdaptiveTimeMask(6400, 16000)`（每 1 s 一个、最长 0.4 s）→ `AddNoise`（仓库自带 `datamodule/babble_noise.wav`，SNR ∈ {−5,0,5,10,15,20,∞} 均匀采样）→ `layer_norm`（逐语句 z-norm）。
- 音频（test）：`AddNoise(snr_target)`（默认 `999999` → 实际不加强）→ `layer_norm`。
  ⚠️ 论文说训练噪声"从 −5 dB 到 ∞ 均匀选"，代码是 7 档均匀选（含干净），实际干净比例 1/7 ⇒ 表 5 复现时数字会偏，记录时写明。**代码只能加 babble**（`NOISE_FILENAME` 写死），pink/white 要自己换噪声文件（属于二次开发）。

### 5.2 训练命令（`main`，单卡，T2 用这个）

```bash
export SLURM_JOB_ID=0          # ⚠️ 必须！train.py 里 args.slurm_job_id = os.environ["SLURM_JOB_ID"]，非 Slurm 机器不加会 KeyError
python train.py \
  --exp-dir=/data/exp --exp-name=vsr_lrs3_23h_base \
  --modality=video \
  --root-dir=/data/prep \
  --train-file=lrs3_train_transcript_lengths_seg16s.csv \
  --val-file=lrs3_test_transcript_lengths_seg16s.csv \
  --test-file=lrs3_test_transcript_lengths_seg16s.csv \
  --num-nodes=1 --gpus=1 --max-frames=1200 --lr=2e-4 --max-epochs=75
```

- `--modality` 用 `video`（main 的 choices 只有 `audio`/`video`，没有 `visual`）。
- `--max-frames=1200` 是显存保守起始值；显存富余再往上试 1600 / 1800（1800 在 24 GB 上临界，见 §8）。改帧数就同步记录，别偷偷改。
- `--val-file` 官方就默认指 test 集。✅ 好消息：checkpoint 是按 `monitoring_step` 挑的（`ModelCheckpoint(monitor="monitoring_step", mode="max")`），**不看 val loss**，所以"test 当 val"不会污染模型选择，只有监控意义。
- `--weight-decay`、`--train-num-buckets`（默认 400）可显式写上，别依赖默认。
- ⚠️ **`--max-epochs` < 10 会在训练结束时崩**：`train.py` 最后调 `ensemble()`，它按 `range(max_epochs-10, max_epochs)` 找 `epoch={n}.ckpt`，5 epoch 就会去找 `epoch=-5.ckpt` → `FileNotFoundError`。训练本身已经跑完、ckpt 也存着，只是没有 `model_avg_10.pth`。→ 短跑验证请用 **`--max-epochs=10`**（刚好凑齐 0–9），或者接受这个 traceback。
- 若想保持有效 batch，main 没有梯度累积参数，只能在 `Trainer(...)` 里加 `accumulate_grad_batches=N`（1 行改动，记进实验记录）；也可以老老实实"降 max_frames + 降 lr"。

### 5.3 LRS3 两阶段配方（只保留单卡能做的第 1 步）

1. 先造 23 h 子集（≤4 s 语句）：§3.4 的"先筛时长再预处理"最省时间；要用官方脚本就是 `limit_length.py --max-length 100`；
2. 23 h 从头训，lr **2e-4**、75 epoch → 对照 `vsr_trlrs3_23h_base.pth`（v1 zoo **96.6%**，main zoo **93.0%** WER）。⚠️ 官方这个 ckpt 的前端是 **LRW 预训练**的（论文 §3.3："ResNet-based front-end module pre-trained on LRW"），仓库没放 LRW 权重，所以你自己从零训大概率比 93/96.6 更差——T2 只看趋势，不看绝对值；
3. ~~用它在 438 h 上 lr 1e-3 微调~~ ← **已删除（T3，单卡需 19–20 天）**。

### 5.4 checkpoint 与磁盘（新增）

`ModelCheckpoint(save_top_k=10, save_last=True)` 保 10 个 + `last.ckpt`，每个含模型参数 + Adam 状态 ≈ **3 GB**（1 GB 参数 + 2 GB 优化器状态），**一次实验 ≈ 30–35 GB**。跑几次 23 h 实验就能吃掉 100 GB+，清理节奏写进计划。

训练中途被杀就没有 `model_avg_10.pth`；只评单 epoch ckpt 会明显差 0.5–2 个点。`ensemble()` 只在正常跑完时执行。

---

## 6. 评测

```bash
# main 分支（VSR / ASR）——注意 eval.py 的 --test-file / --pretrained-model-path 都是 required
python eval.py --modality=video --root-dir=/data/prep \
  --test-file=lrs3_test_transcript_lengths_seg16s.csv \
  --pretrained-model-path=/data/ckpt/vsr_trlrs2lrs3vox2avsp_base.pth

# v1.0.0（AVSR；test_file 显式给，默认是 seg24s）
python eval.py data.modality=audiovisual data.dataset.root_dir=/data/prep \
  data.dataset.test_file=lrs3_test_transcript_lengths_seg16s.csv \
  pretrained_model_path=/data/ckpt/avsr_trlrwlrs2lrs3vox2avsp_base.pth

# T1b 噪声鲁棒（表 5 的 babble 列）：同一 ckpt 改 SNR 多跑几次
python eval.py data.modality=audiovisual data.dataset.root_dir=/data/prep \
  data.dataset.test_file=lrs3_test_transcript_lengths_seg16s.csv \
  decode.snr_target=-7.5 pretrained_model_path=/data/ckpt/avsr_trlrwlrs2lrs3vox2avsp_base.pth
```

- 解码设置（两个版本一致）：`beam_size=40`、`ctc_weight=0.1`、**无 LM**（`lm_weight=0.0`）、`length_bonus=0`；WER 按词级 edit distance（`torchaudio.functional.edit_distance`），只做 `lower().split()`，**没有加 LM/WFST 重打分、也没有文本归一化**。
- ⚠️ 但这和**论文**不同：论文的 VSR 结果接了外部 LM（§3.3 脚注），发布代码没有。所以 VSR 20.3（无 LM）vs 论文 19.1（有 LM）不是"复现失败"；ASR/AVSR 论文也没用 LM，0.93 vs 0.9 基本对齐。
- ✅ WER 不会写到文件里，只在 Lightning 的 test 日志里打印 `wer`（两个版本都是 `self.log("wer", ...)`）——**手动抄进实验记录**。
- `--val-file` 默认就是 test 文件（官方如此），训练中看到的 `loss_val` 只在 test 集上监控，**不要用它挑模型**（也挑不了，见 §5.2）。
- 单条视频快速核验（仅 v1.0.0）：`python demo.py data.modality=video pretrained_model_path=... file_path=xxx.mp4`。⚠️ `demo.py` 默认 `detector="retinaface"`（`InferencePipeline.__init__`），所以要装 ibug 那两个包；实在装不动可以用 `tutorials/mouth_cropping.ipynb`（mediapipe）先裁嘴再喂前向，但**只作定性检查**（mediapipe 是 4 点裁剪，和官方 68 点口径不同，别用它算 WER）。

### 官方 ckpt 与预期指标（LRS3，WER %）

**main zoo（2025-01 精简版，配合 main 代码 + seg16s）**

| ckpt | 训练数据 | README 报 WER | MD5 前 5 位 |
|---|---|---|---|
| `vsr_trlrs3_23h_base.pth` | 23 h（README 表格误写成 438） | **93.0** | `fc8db` |
| `vsr_trlrs3_base.pth` | 438 h | 36.0 | `c00a7` |
| `vsr_trlrs3vox2_base.pth` | 1759 h | 24.6 | `774a6` |
| `vsr_trlrs2lrs3vox2avsp_base.pth` | **3291 h** | 20.3 | `49f77` |
| `asr_trlrs3_base.pth` | 438 h | 2.0 | `8af72` |
| `asr_trlrs3vox2_base.pth` | 1759 h | 1.0 | `f0c5c` |

**v1.0.0 zoo（配合 v1.0.0 代码）**

| ckpt | 训练数据 | README 报 WER | MD5 前 5 位 |
|---|---|---|---|
| `vsr_trlrs3_23h_base.pth` | 23 h | 96.6 | `50c88` |
| `vsr_trlrs3_base.pth` | 438 h | 36.7 | `ea3ec` |
| `vsr_trlrs3vox2_base.pth` | 1759 h | 25.0 | `0a126` |
| `vsr_trlrwlrs2lrs3vox2avsp_base.pth` | 3448 h | 20.3 | `a896f` |
| `asr_trlrs3_23h_base.pth` | 23 h | 72.5 | `87d45` |
| `asr_trlrs3_base.pth` | 438 h | 2.04 | `4fa87` |
| `asr_trlrs3vox2_base.pth` | 1759 h | 1.07 | `7beab` |
| `asr_trlrwlrs2lrs3vox2avsp_base.pth` | 3448 h | 0.99 | `dc759` |
| `avsr_trlrwlrs2lrs3vox2avsp_base.pth` | 3448 h | **0.93** | `6b3c5` |

- 对应论文：VSR 19.1（3448 h，**有 LM**）、ASR 1.0、AVSR 0.9（表 4）；VSR 438 h 论文 36.3（不是 36.0）。
- ⚠️ 仓库 zoo 与论文数字有 ±0.1–1.3 的差，**验收基准用"README 里那张表的数字"，不用论文表格数字**，并且**同版本内比较**。
- ❓ 权重都在 Google Drive（各版本 README 的 Model zoo 有直链）；国内建议先下到云端机器（AutoDL/T640 之类）再传，别在本地 Windows 直连。下完先对 MD5 前 5 位。

### 表 5 只复现 babble 列（重要限制）

- 仓库的 `AddNoise` 只有 `datamodule/babble_noise.wav`（15 MB），`NOISE_FILENAME` 写死；`AudioTransform` 也没有 noise-type 参数。→ **babble 一列（含 A 8.3 vs AV 5.6 @ −7.5 dB）可以直接复现**；pink/white 两列必须自己补噪声文件并改代码（`AddNoise(noise_filename=...)` 其实留了口子，但 `data_module.py` 没往下传，得改一行），属于二次开发，按需决定。
- 表 5 的 A 基线请用 v1.0.0 的 `asr_trlrwlrs2lrs3vox2avsp_base.pth`（3448 h，0.99），而不是 main 的 438 h ckpt，否则和 AV 模型不同源。

---

## 7. 验收标准（写进实验记录，抄这张表）

| 检查项 | 通过条件 |
|---|---|
| 环境（main） | 能 `import torch, pytorch_lightning, sentencepiece, av`；能对一条 mp4 跑通 `torchvision.io.read_video` + `torchaudio.load` |
| 环境（v1.0.0，仅当要评 AVSR） | 额外能 `import fairseq, hydra`（fairseq 实际只用到 `fairseq.data.data_utils.batch_by_size` 一个函数，见 §9） |
| 数据完整性 | merge 后打印的总小时数对得上（LRS3 训练集 ≈ **438 h、约 15 万段**：pretrain 118,516 + trainval 31,982，pretrain 长片段切分后段数会更多；test = 1,321 ± 若干被跳过的坏片段）；随机抽样 20 条 `.mp4` 时长与 `input_length/25` 相符 |
| 标签正确性 | 随机 5 条 csv 的 `token_id` 用 `TextTransform.post_process` 还原，与 `.txt` 的 `Text:` 行**词序语义一致**（注意 §3.2 的切片细节，别按字符严格比对）；同一片段不该出现重复/串行 |
| 官方 ckpt 复现（T1） | 与 **README 报数**差 **≤ 0.5 绝对**；差 > 1 先查：是否拿错版本权重、test_file 是否指到不存在的文件、mp4 是否被重复预处理、beam/ctc 参数是否被改 |
| 噪声鲁棒（T1b，babble） | SNR 降低时 AV 相对 A 的优势单调放大，−7.5 dB 时 AV ≈ 5–7、A ≈ 8–9 |
| 训练可复现（T2） | 10 epoch 内 `decoder_acc` 明显上升、CTC loss 单调降；跑满 75 epoch 后 WER 落 **93–98**（没有 LRW 预训练，偏高正常） |
| 显存 | 训练全程 `nvidia-smi` 无 OOM、峰值显存 < 23 GB，快照存档 |

实验记录建议字段：`version, modality, data_hours, seg, max_frames, lr, wd, world_size, precision, peak_vram_GB, wer, delta_vs_readme, notes`。

---

## 8. 算力与时间（单张 4090，需实测校准）

算法基线：单卡 4090 在 fp32、无 AMP 下粗估 **1400–2000 帧/s**（≈ 56–80× 实时）。所以"一个 epoch 的 GPU 小时 ≈ 数据小时数 / 60"，实际会被 mp4 解码 IO 拖慢 10–30%。❓ 用 100 step 实测校准：`帧/s = max_frames × steps / 秒`。

| 配置 | 数据 | epoch | 单卡 4090 GPU 小时 | 实际挂机时间（粗估） |
|---|---|---|---|---|
| T0 环境核验 + demo | 1 条视频 | — | 忽略 | 半天（装环境为主） |
| 预处理（test） | 0.9 h | — | — | 10–30 min（单进程） |
| 预处理（23 h 子集） | 23 h | — | — | 2–4 h（4 进程） |
| T1 官方 ckpt 评测（VSR） | LRS3 test 0.9 h | — | 1–2 | 1–3 h（含模型加载、beam 40 解码） |
| T1b 噪声鲁棒（5 档 SNR × A/AV） | 同上 | — | 3–10 | 半天 |
| T2 23 h 子集 · 短跑验证 | 23 h | 10 | ~4–5 | 几小时 |
| T2 23 h 子集 · 完整 | 23 h | 75 | **~25–30** | **1–1.5 天** |
| ~~T3 438 h 微调~~ | ~~438 h~~ | ~~75~~ | ~~~460~~ | ~~19–20 天~~（已删除） |

**显存（这是单卡最硬的一条）**：88×88 输入 + 250 M 参数 + `max_frames`，fp32 无 AMP 时大致线性于帧数——`max_frames=1800` 约需 18–24 GB（24 GB 卡临界，容易 OOM 或只剩几百 MB 余量），`1200` 约 14–17 GB，`800` 约 10–12 GB。❓ 以上是经验值，**必须自己 `nvidia-smi` 实测后写进记录**（`nvidia-smi --query-gpu=memory.used --format=csv -l 1`）。

显存不够的三条路（按推荐顺序）：
1. 降 `--max-frames` 到 1200/800（不能低于最长片段，16 s 段 ≥400），同时按比例降 lr，记录里注明"batch 与论文不同源"；
2. 想保持有效 batch 就加梯度累积（main 需在 `Trainer` 加 `accumulate_grad_batches=N`，1 行改动，记进记录）；
3. 最后才考虑开 AMP——能省 30–40% 显存、快 20–30%，但会让"自己训的数字"和"官方 ckpt 的数字"不同源，只能做趋势对比，而且 main 要改一行代码。

**2080 Ti 的定位**：11 GB 显存装不下 `max_frames` 上千的 250 M 训练（大概只能到 300–500 帧，等于训练失去意义）。但它很适合**干预处理**（retinaface 检测 / 视频裁剪），可以把 4090 让给训练/评测；也可以跑单条 `demo.py`、小样本前向调试。**不要把它和 4090 组 DDP**。

---

## 9. 已知坑清单（按"最容易踩"排序）

1. **版本 × 权重混用**：main 与 v1.0.0 的 `state_dict` key 不同（v1 前端在 `encoder.frontend`，main 是 `frontend`+`proj_encoder`），互灌直接报 missing keys；两个 zoo 的数字也不同。先按 §0.1 定表，再下权重。另外 **v1.0.0 的 `train.py` 按发布代码训练不了 VSR/ASR**（`ModelModule` 只在 `["audio","visual"]` 分支 import，而数据集只认 `"video"`），只用它评测。
2. **`main` 的预处理脚本必崩**：`if args.gpu_type != "cuda" or "mps":` 永远为真 → 用 v1.0.0 的 `preparation/` 脚本，或把那一行改成 `not in ["cuda","mps"]`。
3. **`merge.py --groups 1` 报 assert**：groups=1 时 preprocess 已写出最终 csv，不要 merge。
4. **`SLURM_JOB_ID`**：main 的 `train.py` 直接 `os.environ["SLURM_JOB_ID"]`，非 Slurm 环境必须 `export SLURM_JOB_ID=0`（Windows 下 `$env:SLURM_JOB_ID=0`，但别在 Windows 上训练，见第 12 条）。
5. **卡数参数**：main `--num-nodes=1 --gpus=1`。留默认 `4/8` 会直接报错或悄悄改掉 global batch。
6. **`--max-epochs` < 10 → 训练结束时 `ensemble()` 崩**（找 `epoch=-5.ckpt`）。短跑用 10 epoch。
7. **global batch 语义**：论文 global batch = 32 卡 × 1800 = 57600 帧；单卡 1200 帧，差 48 倍。**自己训的 WER 只能看趋势**，组会汇报先说清楚。
8. **`max_frames`**：论文 1800、main 默认 1600、v1 默认 1800；单卡建议 1200 起步，且必须 ≥ 数据最长片段（`CustomBucketDataset` 里有 assert）。
9. **weight decay**：两版代码都是 0.03，main README 写 0.05 → 显式传参。
10. **梯度裁剪**：main 10.0、v1 5.0，别照抄。
11. **没有水平翻转**：released 代码（两版一致）缺论文写的 horizontal flip。建议不加、只在记录里注明。
12. **别在 Windows 上训练**：`num_workers=10/12` + DataLoader 多进程 + `torchvision.io` 视频解码在 Windows 上又慢又容易出 spawn 问题；训练/评测放 Linux（WSL2 也比原生强），Windows 只用来改文档、传数据。
13. **`torchvision.io.read_video` / `torchaudio.load` 后端**：`av_dataset.py` 和预处理都用它们读 mp4；v1.0.0 明确要求 `ffmpeg<5`。torch/torchvision 越新越容易撞上 "video IO 迁到 torchcodec"（报 `Could not load libtorchcodec` / 解码失败）。**一开始就钉一套 2024 年的组合**（如 torch 2.3 + torchvision 0.18 + torchaudio 2.3 + PL 2.3 / 或 v1 的 torch 2.0.1 + PL 1.5.10 + ffmpeg<5），装完立刻用一条 mp4 验 `read_video` 和 `torchaudio.load`。
14. **IO 是单卡的第二个瓶颈**：`DataModule` 里 `num_workers` 写死 10（v1 是 12），4090 算得快，worker 少了 GPU 一直等数据。训练启动后看 `nvidia-smi` 的 util，长期低于 80% 就加 worker / 换本地 NVMe，别急着怀疑模型。
15. **`pytorch-lightning` 版本**：v1.0.0 锁 1.5.10（`DDPPlugin`、`Trainer(gpus=...)` 旧 API）；main 用 2.x（`devices=`、`DDPStrategy`）。装错版本直接 import error，**两者不能共用同一 conda env**（单卡也要建两个环境）。
16. **fairseq**：v1.0.0 只在 `datamodule/samplers.py` 用了 `from fairseq.data import data_utils`（就一个 `batch_by_size`），但 `eval.py` 也会 import 这个模块，所以**评 AVSR 也躲不开 fairseq**。python 3.8 + 老 torch 才能编得动；如果编译死活过不去，理论上可以写一个 ~20 行的 `batch_by_size` 兼容实现顶上（不改仓库其他代码，但要记录为"二次开发"）。只关心 VSR/ASR 就**直接跳过 v1.0.0，省掉这个最大的装环境坑**。
17. **检测器是硬门槛**：`preparation/requirements.txt` 不含检测器，retinaface 需要 `ibug.face_detection` + `ibug.face_alignment`（git-lfs 权重）；而且 `--detector` 必须和 landmarks 格式配套（官方 pkl 是 68 点 → 只能 `retinaface`；`mediapipe` 是 4 点裁剪，混用会静默产出垃圾数据）。给 landmarks 也会实例化检测器，所以躲不开安装。
18. **LRS3 `.txt` 格式**：头两行是 `Text: ...` / `Conf: ...`，之后是 `WORD START END ASDSCORE` 对齐表。`preprocess` 对 trainval/test 取第一行 `[2:]`、对 pretrain 用对齐表切分；格式不对就会**静默产出空 csv**。跑完先 `wc -l` + 抽查。
19. **Wandb**：main 的 `train.py` 写死 `WandbLogger`，没装/没登录会报错或卡住 → `pip install wandb`，并 `export WANDB_MODE=offline`（或 `disabled`）。eval 不需要 wandb。
20. **训练完才平均 ckpt**：`ensemble()` 在 `train.py` 末尾，中途被杀就没有 `model_avg_10.pth`；评估单 epoch ckpt 会明显差 0.5–2 个点。另外**每次实验磁盘 ≈ 30–35 GB**，清理节奏要提前定。
21. **没有 LM**：论文 VSR 用了外部 LM，代码没有 → 20.3 vs 19.1 正常，别当成复现失败。
22. **表 5 只有 babble 能直接复现**：pink/white 需要自己补噪声文件（改一行 `data_module.py`）。
23. **数据 licence**：LRS3/LRS2 都需签协议，**不可分发**；写论文/报告时只能引用，不能附数据。

---

## 10. 建议的落地顺序（一周内可完成的"最小闭环"）

```text
Day 0   先递 LRS3 数据申请（1–2 周审批），同时开始装环境
Day 1   main 环境（py3.10 + torch 2.3 + PL 2.3）→ import 全通 → tutorials/ 跑通单条前向；
        顺手 clone v1.0.0 建第二个 env（py3.8 + torch 2.0.1 + PL 1.5.10 + fairseq + ffmpeg<5）
Day 2   LRS3 test 预处理（0.9 h，单进程 10–30 min）→ 抽查 20 条 → main 上 eval VSR 20.3（★ 第一个硬证据）
Day 3   换 v1.0.0 env：demo.py 一条视频 → AVSR 0.93（★ 第二个硬证据）；
        有余力再跑 babble 的 2–3 档 SNR，看表 5 方向
Day 4   23 h 子集：先按时长筛原始片段（§3.4）→ 只预处理这 23 h（2–4 h）→ merge 打印小时数确认
Day 5-6 单卡练 10 epoch：看 CTC loss 单调降、decoder_acc 上升、峰值显存快照
Day 7   想证明"能跑满"再挂 1–1.5 天跑 75 epoch，看 WER 落 93–98；同时整理实验记录
```

产出物建议：`实验记录.csv`（字段见 §7）+ 每条实验的 `nvidia-smi` 峰值快照 + train log + `wer` 打印记录。做到 T1 就能在组会/报告里给出"代码可复现、数字对齐"的结论，T2 再补一句"训练管线在单卡上验证通过、受 batch 限制只做趋势对比"。

---

## 11. 参考

- 论文：Ma et al., *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*, ICASSP 2023, pp.1-5, DOI `10.1109/ICASSP49357.2023.10096889`
- 代码：https://github.com/mpc001/auto_avsr （`main` / `v1.0.0`），Apache-2.0
- 数据预处理说明：`preparation/README.md`；检测器安装：`preparation/tools/README.md`；自定义数据集格式：`INSTRUCTION.md`
- 相关底座：AV-HuBERT（https://github.com/facebookresearch/av_hubert ）、RAVEN、ESPnet、torchaudio（AV-ASR 实时示例 `pytorch/audio/examples/avsr`）

---
