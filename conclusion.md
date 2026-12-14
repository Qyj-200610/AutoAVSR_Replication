# 项目总结：Auto-AVSR 单卡复现（T2 训练管线）

> 目标：在**单张 RTX 4090（24 GB）**上用 mmengine 复现 Auto-AVSR 的数据 → 训练 → 评测 → 推理全流程，
> 并在 23 h 子集上完成 VSR 训练与测试。
>
> **当前状态（2026-12-11）**：WER≈100% 的**根因已定位并修复**——decoder 误用了
> post-norm，官方（espnet）是 **pre-norm**（见 §5 #11）。修复后过拟合 4 条样本 600 步：
> **acc 0.98，3/4 条 beam 与 gt 完全一致**。旧 ckpt 作废，**需用修复后的代码重训 23 h（约 11 h）**，
> 然后再测 WER。
>
> 命令入口：[`命令大纲.md`](docs/命令大纲.md)　｜　工程说明：[`../README.md`](README.md)　｜　论文/环境坑：[`AutoAVSR_复现指南.md`](docs/AutoAVSR_复现指南.md)

---

## 0. 目标与主线（2026-12-14 起）

- **最终目标：复现 Auto-AVSR 的 AVSR（音视频）模型**；VSR/ASR 只作消融/对照。
- 官方结果（模型库）：VSR 23 h **96.6** %WER、VSR 438 h 36.7、VSR 3448 h 20.3；
  **AVSR 3448 h 0.93 %WER**（`avsr_trlrwlrs2lrs3vox2avsp_base.pth`，v1.0.0）。
- 关键结论：**23 h 从零训的天花板就是 ~100% WER**（官方 23 h ckpt 也为 96.6%），
  所以我们 23 h 的 ~100% 不是代码 bug；v2 的 0.30 val acc 也落在同一上限内。
- 已完成：AVSR 双流 `avsr_dummy` 训练/验证跑通；官方 v1.0.0 AVSR 权重转换工具
  （`tools/convert_official_avsr_ckpt.py`）验证 1380 张量、missing=0 / unexpected=0；
  新增 `configs/avsr/avsr_lrs3_23h.py` / `_438h.py`（clip 5.0，官方 v1.0.0 配方）。

## 1. 交付物

| 类别 | 内容 |
|---|---|
| 模型 | 视觉 3D-Conv + ResNet18 → 512；音频 1D-ResNet18 → 512；投影 512→768；12× Conformer（d=768, ffn=3072, heads=12, conv k=31）；AV 双流 + MLP 融合 1536→8192→768；6 层 Transformer decoder；CTC + attention 联合损失（0.1/0.9） |
| 参数量 | VSR **250.3 M**、ASR **242.9 M**、AVSR **443.9 M**（论文 250.4 / 243.1，差 0.1–0.2 M） |
| 数据管线 | `AVSRDataset` + `ByFrameCountBatchSampler` + 变长 collate + PackInputs（含 `<sos>/<eos>`） |
| 训练 | mmengine Runner；AdamW lr 2e-4，wd 0.03，grad clip 10，cosine 75 epoch（按 iter 换算） |
| 解码 | attention beam search（beam 40）+ CTC 前缀最终重打分（ctc_weight 0.1，无 LM） |
| 工程 | 28 个模块、16 个配置、15 个脚本、19 个单测；TensorBoard 落盘；断点续训；tmux 后台 |
| 文档 | README、复现指南、命令大纲、本总结 |

## 2. 实际训练/评测环境与配置

| 项 | 值 |
|---|---|
| GPU | RTX 4090 24 GB（训练峰值显存 **12,060 MB**；测试约 1.3 GB） |
| 数据 | LRS3 预处理产物，`≤100 帧` 子集：**40,343 段 / 26.86 h** |
| 训练 label | `/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv` |
| 测试 label | `/public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv`（1,321 段 / 0.84 h） |
| 词表 | 官方 `unigram5000`：**5047 piece（id 1..5047）**，token_list **5049**（eos=5048） |
| batch | `max_frames=1200`（约 19–20 段/batch），**2,068 iter/epoch** |
| 训练量 | **75 epoch / 155,092 iter**，0.24 s/iter，**约 11.0 h** |
| 测试量 | 1,321 段，0.735 s/段，**约 16.4 min**（两次运行结果一致） |
| 其他 | 单卡、fp32、`num_workers=10`、无 LM、无外部数据 |

## 3. 实际结果

### 3.1 训练集（每 epoch 平均）

| epoch | loss | loss_ctc | loss_att | decoder_acc |
|---|---|---|---|---|
| 1 | 70.02 | 8.62 | 76.85 | 0.115 |
| 5 | 58.63 | 6.56 | 64.41 | 0.205 |
| 10 | 57.05 | 6.46 | 62.67 | 0.209 |
| 20 | 54.56 | 6.37 | 59.91 | 0.237 |
| 30 | 50.70 | 6.32 | 55.63 | 0.270 |
| 40 | 46.12 | 6.29 | 50.54 | 0.331 |
| 50 | 42.06 | 6.26 | 46.04 | 0.399 |
| 60 | 39.28 | 6.25 | 42.95 | 0.447 |
| 70 | 37.94 | 6.23 | 41.46 | 0.474 |
| **75** | **37.81** | **6.23** | **41.32** | **0.477** |

- 单条 log 最低 loss：**33.07**；最后一个 iter 的 `decoder_acc`：**0.5425**（max 0.5966）。
- lr 按 cosine 从 2e-4 衰减到 ~1e-12；grad_norm 稳定在 90–100（峰值 417）。

### 3.2 验证集（1,321 段，每 epoch）

| epoch | val/loss | val/decoder_acc |
|---|---|---|
| 1 | 49.78 | 0.2381 |
| 10 | 45.73 | 0.2891 |
| 20 | 44.91 | 0.2981 |
| **27** | 44.66 | **0.2998（最佳）** |
| **32** | **44.59（最佳 loss）** | 0.2913 |
| 40 | 44.70 | 0.2815 |
| 50 | 45.06 | 0.2779 |
| 60 | 45.50 | 0.2713 |
| 70 | 46.40 | 0.2654 |
| 75 | 46.88 | 0.2652 |

**约第 27–32 epoch 后开始过拟合**：训练 loss/acc 继续改善（37.8 / 0.477），
验证 loss 反而从 44.59 升到 46.88、验证 acc 从 0.300 降到 0.265。26.9 h 数据对 250 M 参数偏小。

### 3.3 测试集（1,321 段）——**结果异常**

| run | 权重 | 样本数 | test/wer | 耗时 |
|---|---|---|---|---|
| `20261205_201614` | `model_avg_10` | 1,321（全量） | **100.7280** | ~16.4 min |
| `20261206_125225` | `model_avg_10` | 1,321（全量） | **100.7280** | ~16.4 min |
| `20261210_214330` | **`epoch_66`** | 50（`test50.csv`） | **97.7654** | ~1 min |

- 两次全量 test（avg10）的 WER **逐位相同**（100.72800808897877），说明结果确定、可复现；
  日志实测 0.735 s/段（含 beam search 40），显存 ~1.3 GB。
- 换成 `epoch_66`（幸存权重里最不过拟合的）后，50 条子集 WER = **97.77%**。
  两行数字**样本不同、不能直接比较**，但都落在 98–101%，说明**换权重并没有解决问题**，
  失败模式相同（输出几乎全空）。
- 该 run 的逐句预测在 `work_dirs/vsr_lrs3_23h/pred50_ep66.tsv`（未同步回来）；
  日志里暂时看不到预测内容 —— 已改 `tools/test.py`：测试结束会打印
  `[test] empty hypotheses: n/N` 和 3 条 `gt/hyp`，以后只同步 `work_dirs` 就能诊断。

### 3.5 v2 正式训练（官方对齐 + 梯度累积，50 epoch）——**仍卡在 0.30**

run `20261213_202737`：`max_frames=1600`、`accumulative_counts=4`、50 epoch，**77,049 iter ≈ 19k 优化步**
（与官方 8 卡 75 epoch 的 18.7k 步同量级）。显存峰值约 15 GB。

| epoch | train loss | ctc | att | train acc | val loss | val acc |
|---|---|---|---|---|---|---|
| 1 | 87.9 | 108.2 | 85.7 | 0.082 | 58.41 | 0.1803 |
| 5 | 62.9 | 67.2 | 62.4 | 0.207 | 53.51 | 0.2638 |
| 8 | 58.8 | 66.5 | 58.0 | 0.240 | 51.94 | 0.2888 |
| **11** | — | — | — | — | 51.0 | **0.3006（最佳）** |
| 15 | 51.6 | 65.7 | 50.0 | 0.327 | 50.42 | 0.2964 |
| 20 | 47.0 | 65.1 | 45.0 | 0.395 | **50.32（最佳 loss）** | 0.2914 |
| 30 | 40.5 | 64.6 | 37.8 | 0.526 | 51.11 | 0.2762 |
| 50 | 36.3 | 63.9 | 33.3 | **0.606** | 52.87 | 0.2714 |

- **train acc 0.606 vs val acc 0.30**：ep11 之后继续过拟合，和修复前完全一样的天花板；
- CTC loss 只从 108 降到 63.9（官方全量 23h 会低得多），说明 CTC 分支仍学得很少；
- 本次没有跑 test（`scalars` 无 `test/wer`）。

**结论：训练流程/代码链路已经通了，但"val acc 0.30"这个天花板不是训练配置能解释的**——
下一步应确认视频/标签质量（见 §9 P0），而不是继续调 lr/epoch。

### 3.4 结果判读：WER 97–101% 意味着什么

100.73%（全量 avg10）与 97.77%（50 条 epoch_66）的形状，都基本等于「**绝大多数 utterance 的预测是空串**」：

- 空预测时 WER = 100%（全部算删除）；100.73% 多出的 0.73% 对应少量插入词，
  即只有极少数句子输出了内容；50 条子集的 97.77% 同理（少数句子蒙对/多出几个词）。
- 训练集教师强制 acc 0.477（末条 log 0.5425）说明模型**不是随机初始化**，
  它确实学到了一些 token；但解码却几乎全空，说明**问题更可能出在解码/推理路径**，
  而不是"模型完全没训起来"。

最可能的原因（按排查优先级）：

1. **eos 过早 / beam search 退化**：`min_len=0`，beam search 用累计 log-prob 排序，
   只要第一步 eos 有较大概率，空串就会赢过所有长候选（空串 score = log p(eos|sos)，
   长候选要累加很多负分）。当前模型 eos 概率偏高，空串因此胜出。
2. **CTC 分支几乎没学到东西**（loss_ctc 6.23 ≈ 每 token 的 -logP 仍很大），
   `ctc_weight=0.1` 的最终重打分可能进一步偏向空候选。
3. **模型本身偏弱**（26.9 h 数据 + 250 M 参数，val acc 最高只有 0.30），
   即使解码修好，WER 也会明显差于论文。

## 4. 结果文件位置

| 位置 | 内容 |
|---|---|
| 服务器 `work_dirs/20261203_202305/` | 训练 run：`vis_data/`（events + scalars.json + config.py）+ 1.9 MB 训练日志 |
| 服务器 `work_dirs/20261205_201614/`、`20261206_125225/` | 两次全量 test（avg10）：各自的 `vis_data/` + 日志 |
| 服务器 `work_dirs/20261210_214330/` | 50 条子集 test（`epoch_66`）：`test/wer=97.77`；dump 在 `work_dirs/vsr_lrs3_23h/pred50_ep66.tsv` |
| 本地仓库 `work_dirs/` | 上述三个 run 的镜像（已同步） |
| 本地 `vis_data/` | `20261203_202305` 的 vis_data 归档副本 |
| `shotcut/decoder_accuracy.png` | 训练曲线截图：decoder_acc ~0.18→0.54，step 155,092，relative 10.99 h |

查看方式：

```bash
# 训练曲线（本地归档也能开）
tensorboard --logdir /public2/yijun-qian/AutoAVSR_Replication/work_dirs --port 6006

# 不开网页：列 tag / 只看 test
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/work_dirs --tag test/

# 导出 CSV
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/work_dirs \
    --csv-out /public2/yijun-qian/AutoAVSR_Replication/work_dirs/scalars_export.csv
```

## 5. 过程中解决的关键问题

| # | 现象 | 根因 | 处理 |
|---|---|---|---|
| 1 | `CUDA error: device-side assert triggered`（报在 `torch.tril`） | label 的 token id（如 5038）≥ `vocab_size=5002`；官方 `unigram5000_units.txt` 实际是 **5047 piece（id 1..5047）** | `model_vocab_size` 改为 **5049**；核对 200/200 行 ids 与「大写文本 + 官方 spm」编码一致 |
| 2 | `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | PyAV 19.0（2026-09）删除了该参数，torchvision 仍会传 | `readers.py` 自动丢弃该参数 + PyAV 直解兜底；备选 `pip install "av<19"` |
| 3 | beam search 永远跑满 max_len、输出空 | attention 目标漏了 `<eos>`，模型学不会停 | `_add_sos_eos`：`ys_in=[sos]+tokens`、`ys_out=tokens+[eos]` |
| 4 | val/test 报 `KeyError: -1`（mmengine `_update_losses`） | 验证步骤返回了 dict，框架按 list 取 `outputs[-1]` | 统一返回 `[RecogSample(...)]` 列表 |
| 5 | `torch.load` 报 `weights_only` 相关错误 | torch 2.6+ 默认 `weights_only=True`，mmengine ckpt 里有 `HistoryBuffer` | `enable_legacy_torch_load()` shim + 显式 `weights_only=False` |
| 6 | config 继承报 `The configuration file type ... must match` / `Duplicate key` | mmengine lazy_import 下 `_base_` 里不能 `import os`；顶层变量跨文件重名 | 路径写字面量；`tokenizer→model_tokenizer/data_tokenizer`、`vocab_size→model_vocab_size` |
| 7 | batch sampler 把 `batch_size` 当样本上限用 | mmengine 会把 dataloader 的 `batch_size` 传进 batch_sampler | 增加 `max_batch_size`，忽略框架传参 |
| 8 | 数据集只读、无法写 `_0to100.csv` | `/public/dataset` 只读 | `limit_length.py --out-csv` 写到仓库 `data/labels/`，config 用绝对路径 |
| 9 | `--cfg-options ann_file=...` 没生效，仍读旧 label | 命令行覆盖容易漏 | config 内置 `label_root`；`tools/train.py` 启动打印 train/val/test 实际 `ann_file` |
| 10 | test WER = 100.73%（≈ 空预测） | 表面像 eos 过早；实际是 #11 的 decoder 结构 bug | 换 `min_len`/纯 CTC/avg10 均无改善，排除了 beam search 与权重问题 |
| 11 | 过拟合 4 条样本 300 步也学不会（acc≈0.06，beam/CTC 全空） | **`TransformerDecoderLayer` 写成了 post-norm**，官方 espnet 是 **pre-norm**；6 层 post-norm 在本任务上训不动（本地 6 层对照：post-norm acc≈0.14/0.43，pre-norm acc=1.000） | 改为 pre-norm；修复后 600 步 **acc 0.98**，3/4 条 beam 与 gt 完全一致（未对上的那条是同一 talk 的连续片段，画面极像） |
| 13 | encoder `rel_diff ≈ 0` 被当成 bug | **官方 checkpoint 也一样**（projector 2.00% → L11 0.00%）：LayerNorm + 12 层残差下该指标本来就会变得很小 | 不再用 `rel_diff` 判断健康度，改用 val acc / WER |

## 6. WER 异常的排查计划（下一步）

**0) 先换权重、先用小样本**：`model_avg_10.pth` 是最后 10 个 epoch（66–75）的平均，正好是过拟合最严重的区间；本次 run 的 `max_keep_ckpts=10` 还把验证最好的 `epoch_32.pth` 删掉了。现在优先用 **`epoch_66.pth`**，并用 `epoch_75.pth` 与 `model_avg_10.pth` 对照（若 `epoch_75` 正常而 avg10 为空 → 平均权重有问题）。
配置已加 `save_best='val/loss'`，以后的 run 会多存一份 `best_val_loss_epoch_*.pth`。
**先用 50 条子集**（约 40 秒）跑通再上全量 1,321 段（约 16 分钟）。

**再做一步决定性对照**：用 10 条**训练集**样本解码（`head -n 10` 写 `train10.csv`）。
若训练样本也 ~100% → 解码/特征路径有问题；若训练样本 WER 明显低 → 是过拟合/数据量问题。

**若训练样本也差，再做过拟合自检**：`python tools/overfit_batch.py configs/vsr/vsr_lrs3_23h.py --num-samples 4 --steps 300 --lr 1e-3`。
acc 能到 1.0 且 beam 还原 gt → 链路正常，问题在数据量；否则是特征/对齐 bug。

**修复 decoder 后仍要查"视频有没有被用上"**：`python tools/check_memory.py configs/vsr/vsr_lrs3_23h.py --checkpoint <best ckpt> --num-batches 8`。
normal 与 zeros 的 acc 差 < 0.02 → 模型只在当语言模型跑。

先确认"预测是否为空"，再决定改解码还是改训练：

```bash
cd /public2/yijun-qian/AutoAVSR_Replication

# ①（新代码）只需看日志这一行：
#    grep "empty hypotheses" work_dirs/<run>/*.log
# 或 dump 逐句预测，直接看 hyp 是不是空串
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_avg10.tsv
head -5 /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_avg10.tsv
awk -F'\t' 'length($3)==0{n++} END{print "empty hyp:", n, "/", NR}' \
    /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_avg10.tsv

# ② 只看 CTC 分支（贪心），判断 CTC 头是否完全塌成 blank
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --cfg-options model.decode.ctc_weight=1.0 \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_ctc.tsv

# ③ 限制最短输出长度，阻止第一步就吐 eos
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --cfg-options model.decode.min_len=5 \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_minlen5.tsv
```

判读：

- ① 里空串占绝大多数 → 解码退化（eos 过早）；③ 若 WER 明显下降，基本可确认。
- ① 里预测非空但全是高频虚词 → 模型欠拟合/特征没学好，要回到训练侧（特征、mask、LR、数据量）。
- ② 若 CTC 输出也几乎为空 → CTC 头塌陷，检查 CTC 权重/梯度、`ctc_weight` 是否 0.1 太小。

## 7. 与官方实现的差异

1. **词表**：论文写 vocab 5000，但仓库实际 `unigram5000` 是 5047 piece → `5049`；这是与论文表格数字差异的来源之一。
2. **beam search**：官方是逐步 joint CTC/attention 搜索；本仓库是 attention beam（beam 40）+ **CTC 最终重打分**（ctc_weight 0.1，无 LM），参数一致但搜索细节不同。
3. **LR schedule**：官方按 iteration；本仓库用 75 epoch 总步数把 cosine 换算到 iter 标度（`auto_iter_schedule`）。
4. **权重不通用**：本仓库 `state_dict` key 与官方 ckpt 不同，T1 必须用官方仓库。
5. **单卡**：无 DDP、无 `SLURM_JOB_ID` 分支。

> 修复记录：decoder 曾误用 post-norm，已改回 espnet 的 **pre-norm**（§5 #11）；修复后的 ckpt 才有效。

## 8. 结论

- **WER≈100% 的根因是模型代码 bug，不是数据或 beam search**：decoder 误用 post-norm，
  6 层 post-norm 学不动（过拟合 4 条样本 300 步 acc 仅 0.06）；改回 espnet 的 pre-norm 后，
  600 步 acc 0.98、3/4 条 beam 完全正确。
- **旧结果全部作废**：`epoch_66` / `model_avg_10` 都是在错误 decoder 下训的，不能作为复现依据；
  之前"train acc 0.477 / val acc 0.30 / WER 100.73%"都是这个 bug 的表现。
- **管线其余部分已验证**：数据读取、词表（5049）、loss/backward、TensorBoard、断点续训、评测工具均正常；19 个单测通过。
- **下一步**：用修复后的代码重训 23 h（约 11 h，新 `work_dir`），再测 WER；通过后再考虑 438 h。
- **v2 重训后仍是 val acc 0.30**：说明代码对齐后天花板没变，瓶颈在数据/特征质量或单卡规模，不是训练循环；下一步先验证视频内容（§9 P0）。

## 9. 后续计划

> 2026-12-14：train/test 视频分布一致（ratio 1.0–1.5、mean 60–150），排除测试集损坏。
> 官方 23 h ckpt WER 96.6%（v1.0.0）/93.0%（main）证明 23 h 天花板 ~100%。
> 目标改为 **AVSR 主线**：

| 优先级 | 事项 | 命令/说明 |
|---|---|---|
| P0 | 双流冒烟（合成数据） | `python tools/make_dummy_data.py && python tools/train.py configs/_smoke_/avsr_dummy.py` |
| P0 | 用官方 v1.0.0 AVSR 权重（3448 h，0.93%）在本仓库评测 | `tools/convert_official_avsr_ckpt.py` → `configs/avsr/avsr_lrs3_23h.py` + `tools/test.py` |
| P1 | 23 h AVSR 训练（lr 2e-4，max_frames 600） | `python -u tools/train.py configs/avsr/avsr_lrs3_23h.py` |
| P1 | 438 h AVSR（lr 1e-3，单卡数天；多卡更实际） | `configs/avsr/avsr_lrs3_438h.py` |
| P2 | 表 5 噪声评测（babble SNR 0/5/10） | `configs/avsr/avsr_lrs3_noise.py` |
| P2 | ASR / AVSR 同流程跑通，凑齐论文表格 | `configs/asr/asr_lrs3_23h.py`、`configs/avsr/avsr_lrs3_eval.py` |

---

*更新时间：2026-12-11；数据来源：`work_dirs/20261203_202305/vis_data/scalars.json`（7,800 条 log）
与 `20261205_201614`、`20261206_125225` 的 `test/wer`。*