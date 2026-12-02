# 音频（ASR）最小可跑配置：同一份假数据，只走音频分支。
#   python tools/make_dummy_data.py
#   python tools/train.py configs/_smoke_/asr_dummy.py
#   python tools/test.py configs/_smoke_/asr_dummy.py \
#       --checkpoint work_dirs/asr_dummy/model_avg_2.pth
_base_ = [
    '../_base_/models/asr_conformer.py',
    '../_base_/datasets/dummy_npz.py',
    '../_base_/schedules/adamw_cosine_75e.py',
    '../_base_/default_runtime.py',
]

vocab_size = 64
tokenizer = dict(type='Dummy', vocab_size=64)

train_pipeline = [
    dict(type='LoadAudio'),
    dict(type='AdaptiveTimeMask', window=6400, stride=16000, key='audio'),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=tokenizer, with_text=False, modality='audio'),
]

eval_pipeline = [
    dict(type='LoadAudio'),
    dict(type='AddNoise', snr_target=999999),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=tokenizer, with_text=True, modality='audio'),
]

model = dict(
    vocab_size=vocab_size,
    tokenizer=tokenizer,
    audio_projector=dict(in_features=512, out_features=64),
    audio_encoder=dict(
        attention_dim=64, attention_heads=4, linear_units=128,
        num_blocks=2, cnn_module_kernel=7),
    decoder=dict(
        vocab_size=vocab_size, attention_dim=64, attention_heads=4,
        linear_units=128, num_layers=2),
    head=dict(vocab_size=vocab_size, encoder_dim=64),
    decode=dict(min_len=2),
)

train_dataloader = dict(
    dataset=dict(pipeline=train_pipeline, modality='audio', with_text=False),
    batch_sampler=dict(max_frames=200),
)
val_dataloader = dict(
    dataset=dict(pipeline=eval_pipeline, modality='audio', with_text=True),
    batch_sampler=dict(max_frames=400),
)
test_dataloader = dict(
    dataset=dict(pipeline=eval_pipeline, modality='audio', with_text=True),
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=40, val_interval=10)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False,
         begin=0, end=1, _scale='epoch'),
    dict(type='CosineAnnealingLR', by_epoch=False,
         begin=4, end=40, eta_min=0.0, _scale='epoch'),
]

optim_wrapper = dict(optimizer=dict(lr=1e-3))

custom_hooks = [
    dict(type='BatchSamplerEpochHook'),
    dict(type='AverageCheckpointsHook', top_k=2),
]

work_dir = 'work_dirs/asr_dummy'
