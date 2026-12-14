# AVSR（音视频）最小可跑配置：双流 + fusion，跑通训练/验证整条链路。
#   python tools/make_dummy_data.py
#   python tools/train.py configs/_smoke_/avsr_dummy.py
#   python tools/test.py configs/_smoke_/avsr_dummy.py \
#       --checkpoint work_dirs/avsr_dummy/model_avg_2.pth
_base_ = [
    '../_base_/models/avsr_conformer.py',
    '../_base_/datasets/dummy_npz.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

vocab_size = 64
tokenizer = dict(type='Dummy', vocab_size=64)

train_pipeline = [
    dict(type='LoadVideo', reader=dict(type='NpyReader')),
    dict(type='LoadAudio'),
    dict(type='CutOrPadAudio', rate_ratio=640),
    dict(type='VideoToTensor'),
    dict(type='RandomCrop', size=88),
    dict(type='Grayscale'),
    dict(type='AdaptiveTimeMask', window=10, stride=25, key='video'),
    dict(type='Normalize', mean=0.421, std=0.165),
    dict(type='AdaptiveTimeMask', window=6400, stride=16000, key='audio'),
    dict(type='AddNoise', snr_target=999999),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=tokenizer, with_text=False,
         modality='audiovisual'),
]

eval_pipeline = [
    dict(type='LoadVideo', reader=dict(type='NpyReader')),
    dict(type='LoadAudio'),
    dict(type='CutOrPadAudio', rate_ratio=640),
    dict(type='VideoToTensor'),
    dict(type='CenterCrop', size=88),
    dict(type='Grayscale'),
    dict(type='Normalize', mean=0.421, std=0.165),
    dict(type='AddNoise', snr_target=999999),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=tokenizer, with_text=True,
         modality='audiovisual'),
]

model = dict(
    vocab_size=vocab_size,
    tokenizer=tokenizer,
    visual_projector=dict(in_features=512, out_features=64),
    visual_encoder=dict(
        attention_dim=64, attention_heads=4, linear_units=128,
        num_blocks=2, cnn_module_kernel=7),
    audio_projector=dict(in_features=512, out_features=64),
    audio_encoder=dict(
        attention_dim=64, attention_heads=4, linear_units=128,
        num_blocks=2, cnn_module_kernel=7),
    fusion=dict(in_features=128, hidden_features=128, out_features=64),
    decoder=dict(
        vocab_size=vocab_size, attention_dim=64, attention_heads=4,
        linear_units=128, num_layers=2),
    head=dict(vocab_size=vocab_size, encoder_dim=64),
    decode=dict(min_len=2),
)

train_dataloader = dict(
    dataset=dict(pipeline=train_pipeline, modality='audiovisual',
                 with_text=False),
    batch_sampler=dict(max_frames=200),
)
val_dataloader = dict(
    dataset=dict(pipeline=eval_pipeline, modality='audiovisual',
                 with_text=True),
    batch_sampler=dict(max_frames=400),
)
test_dataloader = dict(
    dataset=dict(pipeline=eval_pipeline, modality='audiovisual',
                 with_text=True),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=3, val_interval=1)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=1, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=1, end=3, eta_min=0.0, _scale='epoch'),
]

optim_wrapper = dict(optimizer=dict(lr=1e-3))

custom_hooks = [
    dict(type='BatchSamplerEpochHook'),
    dict(type='AverageCheckpointsHook', top_k=2),
]

work_dir = 'work_dirs/avsr_dummy'
