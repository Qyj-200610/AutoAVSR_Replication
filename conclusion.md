# 项目总结：Auto-AVSR 单卡复现（T2 训练管线）

> 目标：在**单张 RTX 4090（24 GB）**上，用 mmengine 复现 Auto-AVSR 的数据 → 训练 → 评测 → 推理全流程，
> 并跑通 23 h 子集的 VSR 训练。论文的 T1（用官方 ckpt 复现 20.3% WER / 0.93 RA）不在本仓库范围，
> 需使用官方 `mpc001/auto_avsr` 仓库。
>
> 命令入口：[`命令大纲.md`](./命令大纲.md)　｜　工程说明：[`../README.md`](../README.md)　｜　论文/环境坑：[`AutoAVSR_复现指南.md`](./AutoAVSR_复现指南.md)

---

## 1. 交付物

| 类别 | 内容 |
|---|---|
| 模型 | 视觉 3D-Conv + ResNet18 → 512；音频 1D-ResNet18 → 512；投影 512→768；12× Conformer（d=768, ffn=3072, heads=12, conv k=31）；AV 双流 + MLP 融合 1536→8192→768；6 层 Transformer decoder；CTC + attention 联合损失（0.1/0.9） |
| 参数量 | VSR **250.3 M**、ASR **242.9 M**、AVSR **443.9 M**（论文 250.4 / 243.1，差 0.1–0.2 M） |
| 数据管线 | `AVSRDataset` + `ByFrameCountBatchSampler`（按总帧数组 batch）+ 变长 collate + PackInputs（含 `<sos>/<eos>`） |
| 训练 | mmengine Runner；AdamW lr 2e-4（23 h）/1e-3（438 h），wd 0.03，grad clip 10，cosine 75 epoch（按 iter 换算） |
| 解码 | attention beam search（beam 40）+ CTC 前缀最终重打分（ctc_weight 0.1，无 LM） |
| 工程 | 28 个模块、16 个配置、15 个脚本、19 个单测；TensorBoard 自动落盘；断点续训；tmux 后台 |
| 文档 | README（工程说明）、复现指南（论文+环境坑）、命令大纲（可复制命令）、本总结 |

## 2. 实际训练环境与配置

| 项 | 值 |
|---|---|
| GPU | RTX 4090 24 GB（峰值显存 **12,060 MB**） |
| 数据 | LRS3 预处理产物，`⟨=100 帧` 子集：**40,343 段 / 26.86 h** |
| 训练 label | `/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv` |
| 验证/测试 label | `/public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv`（1,321 段 / 0.84 h） |
| 词表 | 官方 `unigram5000`：**5047 piece（id 1..5047）**，token_list **5049**（eos=5048） |
| batch | `max_frames=1200`（约 19–20 段/batch），**2,068 iter/epoch** |
| 训练量 | **75 epoch / 155,092 iter**，0.24 s/iter，**约 11.0 h** |
| 其他 | 单卡、fp32、`num_workers=10`、无 LM、无外部数据 |

## 3. 实际结果（run：`20261203_202305`）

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

**结论：约第 27–32 epoch 后开始过拟合**——训练 loss/acc 继续改善（37.8 / 0.477），
验证 loss 反而从 44.59 升到 46.88、验证 acc 从 0.300 降到 0.265。
26.9 h 数据对 250 M 参数偏小，这是预期行为，不是代码 bug。

### 3.3 测试集 WER

**尚未运行**（本次 run 的 `vis_data` 里只有 `val/*`，没有 `test/wer`）。下一步第一条命令就是补这个：

```bash
cd /public2/yijun-qian/AutoAVSR_Replication

# 用最后 10 个 epoch 的平均权重
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/model_avg_10.pth \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_avg10.tsv

# 和验证集最好的 epoch 对比（early-stop 效果）
python tools/test.py configs/vsr/vsr_lrs3_23h.py \
    --checkpoint /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/epoch_32.pth \
    --dump-file /public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h/pred_ep32.tsv
```

## 4. 结果文件位置

| 位置 | 内容 |
|---|---|
| 服务器 `work_dirs/vsr_lrs3_23h/20261203_202305/vis_data/` | `events.out.tfevents.*`（3.9 MB）、`scalars.json`（2.4 MB）、`config.py`（本次 run 完整配置） |
| 本地仓库 `vis_data/` | 上述 vis_data 的归档副本（events + scalars.json + config.py + 同名 json） |
| `shotcut/decoder_accuracy.png` | TensorBoard 截图：decoder_acc 从 ~0.18 升到 0.54，step 155,092，relative 10.99 h |

查看方式：

```bash
# 本地归档也能直接开 TensorBoard
tensorboard --logdir /public2/yijun-qian/AutoAVSR_Replication/vis_data --port 6006

# 不开网页：列 tag 和最后值 / 导出 CSV
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/vis_data --tag val/
python tools/inspect_tensorboard.py /public2/yijun-qian/AutoAVSR_Replication/vis_data \
    --csv-out /public2/yijun-qian/AutoAVSR_Replication/vis_data/scalars_export.csv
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

## 6. 与官方实现的差异

1. **词表**：论文写 vocab 5000，但仓库实际 `unigram5000` 是 5047 piece → `5049`；这是本仓库与论文表格数字差异的来源之一。
2. **beam search**：官方是逐步 joint CTC/attention 搜索；本仓库是 attention beam（beam 40）+ **CTC 最终重打分**（ctc_weight 0.1，无 LM），参数一致但搜索细节不同，WER 会有小差异。
3. **LR schedule**：官方按 iteration；本仓库用 75 epoch 总步数把 cosine 换算到 iter 标度（`auto_iter_schedule`）。
4. **权重不通用**：本仓库 `state_dict` key 与官方 ckpt 不同，T1 必须用官方仓库。
5. **单卡**：无 DDP、无 `SLURM_JOB_ID` 分支。

## 7. 结论

- **管线已跑通并可复现**：26.86 h 子集、75 epoch、11 h 单卡训练完成，loss 94→37.8、CTC 54.6→6.23、教师强制 acc 0.115→0.477，TensorBoard/断点续训/评测/推理全部可用。
- **当前瓶颈是泛化而非收敛**：val 在 ~ep27–32 后过拟合，说明 26.9 h 不足以喂饱 250 M 模型；这不是实现错误。
- **还缺一个数**：测试集 WER（`test/wer`）。补跑后才能与论文 23 h VSR 数字对比。

## 8. 后续计划

| 优先级 | 事项 | 命令/说明 |
|---|---|---|
| P0 | 补跑 test WER（avg10 与 ep32 各一次） | 见 §3.3 |
| P0 | 把 test/wer 写回训练那次 run | `tools/test.py ... --tensorboard-dir .../20261203_202305/vis_data` |
| P1 | 与论文表对比 23 h VSR WER；差距大则查解码（beam/ctc_weight）与 label 规范化 | — |
| P1 | 全量 438 h 训练（lr 1e-3，max_frames 1600） | `bash tools/run_bg.sh configs/vsr/vsr_lrs3_438h.py vsr_438h` |
| P2 | 早停/按 val 选 ckpt；或加大 dropout/label smoothing 抑制过拟合 | 改 config + `ValMetricHook` |
| P2 | 表 5 噪声评测（babble SNR 0/5/10） | `configs/avsr/avsr_lrs3_noise.py` + `--cfg-options model.noise_snr=...` |
| P3 | ASR / AVSR 同流程跑通，凑齐论文表格 | `configs/asr/asr_lrs3_23h.py`、`configs/avsr/avsr_lrs3_eval.py` |

---

*生成时间：2026-12-04；数据来源：`vis_data/scalars.json`（7,800 条 log，75 epoch）与 `vis_data/config.py`。*
