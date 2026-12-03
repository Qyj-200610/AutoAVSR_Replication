# 438 h 全量从头训 VSR（复现指南里标注 T3 的那一档：单卡 ≈19–20 天）。
# 需要 438 h 输入数据；23 h 的短跑请用 vsr_lrs3_23h.py。
_base_ = [
    '../_base_/models/vsr_conformer.py',
    '../_base_/datasets/lrs3_video_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

# 官方从零训 438 h 用 1e-3（32 卡 × 1800 帧的配方）；单卡 batch 小得多，
# 想稳一点可以降到 5e-4 并记录（复现指南 §5.1 / §8）。
optim_wrapper = dict(optimizer=dict(lr=1e-3))

train_dataloader = dict(
    # 显存允许就往 1600/1800 调；必须 ≥ 最长片段（16 s 段 = 400 帧）
    batch_sampler=dict(max_frames=1600),
)

# ---- 服务器路径（按实际部署填）----
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_438h'
