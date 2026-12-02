# 最小可跑配置：小模型 + 假数据，用来验证"训练 → 验证 → 测试 → ckpt 平均"整条链路。
#   python tools/make_dummy_data.py
#   python tools/train.py configs/_smoke_/vsr_dummy.py
#   python tools/test.py configs/_smoke_/vsr_dummy.py \
#       --checkpoint work_dirs/vsr_dummy/model_avg_2.pth
_base_ = [
    '../_base_/models/vsr_conformer.py',
    '../_base_/datasets/dummy_npz.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

# 小模型（结构不变，只缩维度），CPU 也能在几分钟内跑完
model = dict(
    vocab_size=64,
    visual_projector=dict(in_features=512, out_features=64),
    visual_encoder=dict(
        attention_dim=64, attention_heads=4, linear_units=128,
        num_blocks=2, cnn_module_kernel=7),
    decoder=dict(
        vocab_size=64, attention_dim=64, attention_heads=4,
        linear_units=128, num_layers=2),
    head=dict(vocab_size=64, encoder_dim=64),
    tokenizer=dict(type='Dummy', vocab_size=64),
    # 未训练的小模型容易第一步就吐 eos（空串），smoke 里强制最短输出
    decode=dict(min_len=2),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=2, val_interval=1)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=1, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=1, end=2, eta_min=0.0, _scale='epoch'),
]

optim_wrapper = dict(optimizer=dict(lr=1e-3))

train_dataloader = dict(batch_sampler=dict(max_frames=200))
val_dataloader = dict(batch_sampler=dict(max_frames=400))

custom_hooks = [
    dict(type='BatchSamplerEpochHook'),
    dict(type='AverageCheckpointsHook', top_k=2),
]

work_dir = 'work_dirs/vsr_dummy'
