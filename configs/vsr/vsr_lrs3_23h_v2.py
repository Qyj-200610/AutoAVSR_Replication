# 正式训练 v2：对齐官方并补偿单卡 batch。
#   - 官方：8 卡 × 1600 帧 ≈ 160 段/step，75 epoch ≈ 18.7k 优化步
#   - 单卡：1600 帧 ≈ 20 段/step，用 accumulative_counts=4 → ≈80 段/step，
#     50 epoch ≈ 19k 优化步（与官方同量级）
# 其余（lr 2e-4、AdamW(0.9,0.98)、wd 0.03、warmup 5、clip 10、ctc 0.1）见 _base_。
_base_ = ['./vsr_lrs3_23h.py']

train_cfg = dict(max_epochs=50)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=5, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=5, end=50, eta_min=0.0, _scale='epoch'),
]

optim_wrapper = dict(accumulative_counts=4)

train_dataloader = dict(batch_sampler=dict(max_frames=1600))

work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h_v2'
