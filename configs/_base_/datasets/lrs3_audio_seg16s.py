# LRS3 音频（ASR）数据管线。
# 与视觉版共用 CSV；音频用同名 .wav（16 kHz mono）。
# ---- 服务器路径（按实际部署填；换机器时改这里，或用 --cfg-options 覆盖）----
data_root = '/public/dataset/LRS3_preprocessed'
# label 放在**仓库内**的可写目录（数据集只读；原始 label 的词表与 spm 不匹配，
# 用 tools/build_labels_from_text.py 重建到这里，见 README §4.2.1）。
# 如果你的 label 在 dataset 里且词表正确，把 label_root 改成 '<data_root>/labels'。
label_root = '/public2/yijun-qian/AutoAVSR_Replication/data/labels'
train_ann = f'{label_root}/lrs3_train_transcript_lengths_seg16s.csv'
test_ann = f'{label_root}/lrs3_test_transcript_lengths_seg16s.csv'

spm_dir = '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram'
data_tokenizer = dict(
    type='SentencePiece',
    model_path=f'{spm_dir}/unigram5000.model',
    units_path=f'{spm_dir}/unigram5000_units.txt')

noise_path = '/public2/yijun-qian/AutoAVSR_Replication/datamodule/babble_noise.wav'

train_pipeline = [
    dict(type='LoadAudio'),
    dict(type='AdaptiveTimeMask', window=6400, stride=16000, key='audio'),
    dict(type='AddNoise', noise_path=noise_path, snr_levels=(-5, 0, 5, 10, 15, 20, 999999)),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=data_tokenizer, with_text=False, modality='audio'),
]

# 测试默认不加噪（snr_target=999999 → 干净）；做表 5 时把它改成 12.5/7.5/...
eval_pipeline = [
    dict(type='LoadAudio'),
    dict(type='AddNoise', noise_path=noise_path, snr_target=999999),
    dict(type='LayerNorm', key='audio'),
    dict(type='PackInputs', tokenizer=data_tokenizer, with_text=True, modality='audio'),
]

train_dataloader = dict(
    batch_size=1,
    batch_sampler=dict(
        type='ByFrameCountBatchSampler', max_frames=1200, shuffle=True),
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='AVSRDataset',
        data_root=data_root,
        ann_file=train_ann,
        pipeline=train_pipeline,
        modality='audio',
        tokenizer=data_tokenizer,
        with_text=False),
    num_workers=10,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='pad_collate'),
)

val_dataloader = dict(
    batch_size=1,
    batch_sampler=dict(
        type='ByFrameCountBatchSampler', max_frames=2000, shuffle=False),
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='AVSRDataset',
        data_root=data_root,
        ann_file=test_ann,
        pipeline=eval_pipeline,
        modality='audio',
        tokenizer=data_tokenizer,
        with_text=True),
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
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
        modality='audio',
        tokenizer=data_tokenizer,
        with_text=True),
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    collate_fn=dict(type='pad_collate'),
)

val_evaluator = dict(type='LossMetric')
test_evaluator = dict(type='WERMetric')
