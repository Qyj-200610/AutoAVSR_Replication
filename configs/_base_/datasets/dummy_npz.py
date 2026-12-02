# 无数据集 smoke test 用：npy 帧序列 + wav，结构与 LRS3 预处理产物一致。
# 先跑 python tools/make_dummy_data.py 生成 dummy_data/。
data_root = 'dummy_data'
label_dir = 'labels'
train_ann = f'{label_dir}/lrs3_train_transcript_lengths_seg16s.csv'
test_ann = f'{label_dir}/lrs3_test_transcript_lengths_seg16s.csv'

data_tokenizer = dict(type='Dummy', vocab_size=64)

train_pipeline = [
    dict(type='LoadVideo', reader=dict(type='NpyReader')),
    dict(type='VideoToTensor'),
    dict(type='RandomCrop', size=88),
    dict(type='Grayscale'),
    dict(type='AdaptiveTimeMask', window=10, stride=25, key='video'),
    dict(type='Normalize', mean=0.421, std=0.165),
    dict(type='PackInputs', tokenizer=data_tokenizer, with_text=False, modality='video'),
]

eval_pipeline = [
    dict(type='LoadVideo', reader=dict(type='NpyReader')),
    dict(type='VideoToTensor'),
    dict(type='CenterCrop', size=88),
    dict(type='Grayscale'),
    dict(type='Normalize', mean=0.421, std=0.165),
    dict(type='PackInputs', tokenizer=data_tokenizer, with_text=True, modality='video'),
]

train_dataloader = dict(
    batch_size=1,
    batch_sampler=dict(
        type='ByFrameCountBatchSampler', max_frames=200, shuffle=True),
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='AVSRDataset',
        data_root=data_root,
        ann_file=train_ann,
        pipeline=train_pipeline,
        modality='video',
        tokenizer=data_tokenizer,
        with_text=False),
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    collate_fn=dict(type='pad_collate'),
)

val_dataloader = dict(
    batch_size=1,
    batch_sampler=dict(
        type='ByFrameCountBatchSampler', max_frames=400, shuffle=False),
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='AVSRDataset',
        data_root=data_root,
        ann_file=test_ann,
        pipeline=eval_pipeline,
        modality='video',
        tokenizer=data_tokenizer,
        with_text=True),
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    collate_fn=dict(type='pad_collate'),
)

test_dataloader = dict(
    batch_size=1,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='AVSRDataset',
        data_root=data_root,
        ann_file=test_ann,
        pipeline=eval_pipeline,
        modality='video',
        tokenizer=data_tokenizer,
        with_text=True),
    num_workers=0,
    persistent_workers=False,
    pin_memory=False,
    collate_fn=dict(type='pad_collate'),
)

val_evaluator = dict(type='LossMetric')
test_evaluator = dict(type='WERMetric')
