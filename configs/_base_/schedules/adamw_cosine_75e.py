# 论文/官方配方：AdamW(0.9, 0.98), wd=0.03, warmup 5 epoch, cosine 到 75 epoch,
# grad clip 10.0（main 分支；v1.0.0 是 5.0，见复现指南 §5.1）。
#
# 注意：param_scheduler 里的 begin/end 以 **epoch** 书写（`_scale='epoch'`），
# tools/train.py 会用 steps_per_epoch 换算成 iteration，因为官方是按 step 调度。
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=1e-3, betas=(0.9, 0.98), weight_decay=0.03),
    clip_grad=dict(max_norm=10.0, norm_type=2),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=5, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=5, end=75, eta_min=0.0, _scale='epoch'),
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=75, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
