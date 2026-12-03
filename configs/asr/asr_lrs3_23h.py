# 23 h 子集从头训 ASR（audio-only，对应论文表 4 的 A 档）。
_base_ = [
    '../_base_/models/asr_conformer.py',
    '../_base_/datasets/lrs3_audio_seg16s.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

optim_wrapper = dict(optimizer=dict(lr=2e-4))

train_dataloader = dict(
    dataset=dict(
        ann_file='/public2/yijun-qian/AutoAVSR_Replication/data/labels/'
                 'lrs3_train_transcript_lengths_seg16s_0to100.csv'),
    batch_sampler=dict(max_frames=1200),
)

# ---- 服务器路径（按实际部署填）----
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/asr_lrs3_23h'
