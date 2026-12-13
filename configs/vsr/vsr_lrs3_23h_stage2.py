# 阶段二：从阶段一权重出发，切回官方权重 ctc=0.1，65 epoch，lr 2e-4。
# 用法：python tools/train.py configs/vsr/vsr_lrs3_23h_stage2.py \
#           --load-from <REPO>/work_dirs/vsr_lrs3_23h_stage1/epoch_10.pth
_base_ = ['./vsr_lrs3_23h.py']

model = dict(head=dict(ctc_weight=0.1))

optim_wrapper = dict(optimizer=dict(lr=2e-4))

train_cfg = dict(max_epochs=65)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=1, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=1, end=65, eta_min=0.0, _scale='epoch'),
]

work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h_stage2'
