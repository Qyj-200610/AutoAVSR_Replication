default_scope = 'mmengine'

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

# 可视化：LocalVisBackend 写 json，TensorboardVisBackend 写 events 文件。
# 事件目录 = <work_dir>/<timestamp>/vis_data（mmengine 约定），
# 用法：tensorboard --logdir work_dirs --port 6006
# 如果不想装 tensorboard，把下面 TensorboardVisBackend 那一行删掉即可。
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
]
visualizer = dict(type='Visualizer', vis_backends=vis_backends, name='visualizer')

log_processor = dict(by_epoch=True, window_size=50)
log_level = 'INFO'

load_from = None
resume = False

randomness = dict(seed=42, deterministic=False)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    # interval 是"每多少个 iter 打一行日志 + 写一个 TensorBoard 点"；
    # 23 h 子集约 1700 iter/epoch，20 已经足够平滑，想更细就调成 1（文件会大）。
    logger=dict(type='LoggerHook', interval=20, log_metric_by_epoch=True),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=10,
        save_last=True,
        # 只留最后 10 个的话，验证集最好的 epoch（本次是 32）会被删掉；
        # save_best 额外保留一份 best_val_loss_epoch_*.pth，评测优先用它。
        save_best='val/loss',
        rule='less',
        filename_tmpl='epoch_{}.pth'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

custom_hooks = [
    dict(type='BatchSamplerEpochHook'),
    # 对应官方 train.py 末尾的 ensemble()：最后 10 个 epoch 平均
    dict(type='AverageCheckpointsHook', top_k=10),
]
