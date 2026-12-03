# 23 h 子集从头训 VSR（复现指南 §5.3 的 T2）。
#
# 准备 label（任选其一）：
#   a) 先全量预处理再用 tools/limit_length.py 过滤（生成 *_0to100.csv，下面默认用它）
#   b) 按 §3.4 只预处理 ≤4 s 片段，得到的 csv 直接就是 23 h，把 ann_file 改回
#      labels/lrs3_train_transcript_lengths_seg16s.csv 即可
#
# 训练：
#   python tools/train.py configs/vsr/vsr_lrs3_23h.py --work-dir work_dirs/vsr_23h
_base_ = [
    '../_base_/models/vsr_conformer.py',
    '../_base_/datasets/lrs3_video_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

# 官方 README Note：23 h 子集从头训 lr=2e-4（438 h 微调才用 1e-3）
optim_wrapper = dict(optimizer=dict(lr=2e-4))

# ⚠️ 当前 ann_file 指向**全量 438 h**（185,553 段）。官方配方里 438 h 用 lr=1e-3，
#    跑全量时请把上面的 lr 改成 1e-3（或直接用 configs/vsr/vsr_lrs3_438h.py）。
#    想跑 23 h：先 `python tools/limit_length.py --labels-dir <labels> --max-length 100`
#    生成 *_0to100.csv，再把下面 ann_file 改回 'labels/lrs3_train_transcript_lengths_seg16s_0to100.csv'。
train_dataloader = dict(
    dataset=dict(ann_file='/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv'),
    # 单卡 24 GB：1200 帧起步，显存富余再试 1600/1800（复现指南 §8）
    batch_sampler=dict(max_frames=1200),
)

# ---- 服务器路径（按实际部署填）----
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h'
