# AVSR（音视频，Auto-AVSR 主目标）23 h 子集训练配置。
#
# 数据：LRS3 23 h 子集（0to100 过滤后的 label）+ 同名 .wav（16 kHz）。
# 结构：visual_frontend + visual Conformer + audio_frontend + audio Conformer
#       → concat(1536) → MLP(8192, BatchNorm) → 768 → decoder（6 层）。
# 对标官方 v1.0.0 lightning_av.py（audiovisual）：
#   lr 2e-4（23 h 从零训）、AdamW(0.9,0.98)、wd 0.03、warmup 5、cosine 75 epoch、
#   grad clip 5.0、ctc_weight 0.1、label smoothing 0.1、fusion_hdim 8192。
#
# 训练：
#   python tools/train.py configs/avsr/avsr_lrs3_23h.py
# 评测：
#   python tools/test.py configs/avsr/avsr_lrs3_23h.py \
#       --checkpoint <ckpt> --dump-file work_dirs/avsr_lrs3_23h/pred.tsv
#
# 显存：双流 + 两个 12 层 Conformer，4090 24 GB 上 max_frames 建议 600–800；
# 若 OOM 就调小 train_dataloader.batch_sampler.max_frames（--cfg-options）。
_base_ = [
    '../_base_/models/avsr_conformer.py',
    '../_base_/datasets/lrs3_av_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

train_ann = '/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv'

train_dataloader = dict(
    batch_sampler=dict(max_frames=600),
    dataset=dict(ann_file=train_ann),
)
val_dataloader = dict(batch_sampler=dict(max_frames=500))

# 23 h 子集从零训：官方用 lr 2e-4；v1.0.0 AVSR 的 clip 是 5.0（main 是 10）
optim_wrapper = dict(
    optimizer=dict(lr=2e-4),
    clip_grad=dict(max_norm=5.0),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=75, val_interval=1)

work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/avsr_lrs3_23h'
