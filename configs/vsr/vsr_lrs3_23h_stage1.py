# 阶段一：只让 CTC 驱动 encoder（防塌缩），10 epoch，lr 1e-4。
# 目的：先让 encoder 学会"看视频"，再交给 attention decoder。
_base_ = ['./vsr_lrs3_23h.py']

model = dict(head=dict(ctc_weight=1.0))

optim_wrapper = dict(optimizer=dict(lr=1e-4))

train_cfg = dict(max_epochs=10)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=1, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=1, end=10, eta_min=0.0, _scale='epoch'),
]

work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h_stage1'
