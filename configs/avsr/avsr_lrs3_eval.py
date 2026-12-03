# AVSR（A+V）评测 / 微调配置。
#
# ⚠️ 复现指南的 T1（官方 avsr_*.pth 复现 0.93）请用官方 v1.0.0 仓库，本仓库的
# state_dict key 与官方不同，不能互载（README「已知差异」）。
#
# 本配置用于：① 用本仓库自己训的 AVSR 权重评测；② 在 3448 h 数据上微调（单卡不现实）。
#
# 评测：
#   python tools/test.py configs/avsr/avsr_lrs3_eval.py \
#       --checkpoint work_dirs/avsr/model_avg_10.pth
_base_ = [
    '../_base_/models/avsr_conformer.py',
    '../_base_/datasets/lrs3_av_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

train_dataloader = dict(batch_sampler=dict(max_frames=1200))

# ---- 服务器路径（按实际部署填）----
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/avsr_lrs3'
