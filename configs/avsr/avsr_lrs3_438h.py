# AVSR（音视频）全量 438 h 训练配置（目标：接近官方 v1.0.0 的 0.93% WER 量级）。
#
# 官方 v1.0.0 全量配方：lr 1e-3（从零训）、AdamW(0.9,0.98)、wd 0.03、warmup 5、
# cosine 75 epoch、grad clip 5.0、max_frames 1800（8 卡）。单卡 4090 只能降到
# 600–800 帧；训练时间 ≈ 数天，建议多卡或直接用官方权重。
#
# 数据：全量 185,553 段 / 432.98 h。label 需用当前 spm 词表重建到
# data/labels（README §4.2.1），否则 AVSRDataset 会因 token id 越界而早失败。
#
#   python tools/train.py configs/avsr/avsr_lrs3_438h.py
_base_ = [
    '../_base_/models/avsr_conformer.py',
    '../_base_/datasets/lrs3_av_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

train_ann = '/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s.csv'

train_dataloader = dict(
    batch_sampler=dict(max_frames=600),
    dataset=dict(ann_file=train_ann),
)
val_dataloader = dict(batch_sampler=dict(max_frames=500))

# 全量从零训：官方 lr 1e-3；clip 5.0
optim_wrapper = dict(
    optimizer=dict(lr=1e-3),
    clip_grad=dict(max_norm=5.0),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=75, val_interval=1)

work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/avsr_lrs3_438h'
