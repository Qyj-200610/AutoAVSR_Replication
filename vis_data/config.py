custom_hooks = [
    dict(type='BatchSamplerEpochHook'),
    dict(top_k=10, type='AverageCheckpointsHook'),
]
data_root = '/public/dataset/LRS3_preprocessed'
data_tokenizer = dict(
    model_path=
    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
    type='SentencePiece',
    units_path=
    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
)
default_hooks = dict(
    checkpoint=dict(
        filename_tmpl='epoch_{}.pth',
        interval=1,
        max_keep_ckpts=10,
        save_last=True,
        type='CheckpointHook'),
    logger=dict(interval=20, log_metric_by_epoch=True, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmengine'
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
eval_pipeline = [
    dict(type='LoadVideo'),
    dict(type='VideoToTensor'),
    dict(size=88, type='CenterCrop'),
    dict(type='Grayscale'),
    dict(mean=0.421, std=0.165, type='Normalize'),
    dict(
        modality='video',
        tokenizer=dict(
            model_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
            type='SentencePiece',
            units_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
        ),
        type='PackInputs',
        with_text=True),
]
label_root = '/public/dataset/LRS3_preprocessed/labels'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=True, window_size=50)
model = dict(
    decode=dict(
        beam_size=40,
        ctc_candidate_size=40,
        ctc_weight=0.1,
        length_bonus=0.0,
        max_len_ratio=1.0),
    decoder=dict(
        attention_dim=768,
        attention_heads=12,
        dropout_rate=0.1,
        linear_units=3072,
        num_layers=6,
        type='TransformerDecoder',
        vocab_size=5049),
    head=dict(
        ctc_weight=0.1,
        encoder_dim=768,
        label_smoothing=0.1,
        type='CTCAttentionHead',
        vocab_size=5049),
    modality='video',
    tokenizer=dict(
        model_path=
        '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
        type='SentencePiece',
        units_path=
        '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
    ),
    type='AutoAVSR',
    visual_backbone=dict(relu_type='swish', type='VisualResNet18'),
    visual_encoder=dict(
        attention_dim=768,
        attention_dropout_rate=0.1,
        attention_heads=12,
        cnn_module_kernel=31,
        dropout_rate=0.1,
        linear_units=3072,
        num_blocks=12,
        positional_dropout_rate=0.1,
        type='ConformerEncoder'),
    visual_projector=dict(
        in_features=512, out_features=768, type='LinearProjector'),
    vocab_size=5049)
model_spm_dir = '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram'
model_tokenizer = dict(
    model_path=
    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
    type='SentencePiece',
    units_path=
    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
)
model_vocab_size = 5049
noise_path = '/public2/yijun-qian/AutoAVSR_Replication/datamodule/babble_noise.wav'
optim_wrapper = dict(
    clip_grad=dict(max_norm=10.0, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.98,
        ), lr=0.0002, type='AdamW', weight_decay=0.03),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=False,
        end=10340,
        start_factor=1e-06,
        type='LinearLR'),
    dict(
        begin=10340,
        by_epoch=False,
        end=155100,
        eta_min=0.0,
        type='CosineAnnealingLR'),
]
randomness = dict(deterministic=False, seed=42)
resume = False
spm_dir = '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram'
test_ann = '/public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv'
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=1,
    collate_fn=dict(type='pad_collate'),
    dataset=dict(
        ann_file=
        '/public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv',
        data_root='/public/dataset/LRS3_preprocessed',
        modality='video',
        pipeline=[
            dict(type='LoadVideo'),
            dict(type='VideoToTensor'),
            dict(size=88, type='CenterCrop'),
            dict(type='Grayscale'),
            dict(mean=0.421, std=0.165, type='Normalize'),
            dict(
                modality='video',
                tokenizer=dict(
                    model_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
                    type='SentencePiece',
                    units_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
                ),
                type='PackInputs',
                with_text=True),
        ],
        tokenizer=dict(
            model_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
            type='SentencePiece',
            units_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
        ),
        type='AVSRDataset',
        with_text=True),
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(round_up=False, shuffle=False, type='DefaultSampler'))
test_evaluator = dict(type='WERMetric')
train_ann = '/public/dataset/LRS3_preprocessed/labels/lrs3_train_transcript_lengths_seg16s.csv'
train_cfg = dict(max_epochs=75, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_sampler=dict(
        max_frames=1200, shuffle=True, type='ByFrameCountBatchSampler'),
    batch_size=1,
    collate_fn=dict(type='pad_collate'),
    dataset=dict(
        ann_file=
        '/public2/yijun-qian/AutoAVSR_Replication/data/labels/lrs3_train_transcript_lengths_seg16s_0to100.csv',
        data_root='/public/dataset/LRS3_preprocessed',
        modality='video',
        pipeline=[
            dict(type='LoadVideo'),
            dict(type='VideoToTensor'),
            dict(size=88, type='RandomCrop'),
            dict(type='Grayscale'),
            dict(key='video', stride=25, type='AdaptiveTimeMask', window=10),
            dict(mean=0.421, std=0.165, type='Normalize'),
            dict(
                modality='video',
                tokenizer=dict(
                    model_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
                    type='SentencePiece',
                    units_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
                ),
                type='PackInputs',
                with_text=False),
        ],
        tokenizer=dict(
            model_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
            type='SentencePiece',
            units_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
        ),
        type='AVSRDataset',
        with_text=False),
    num_workers=10,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(round_up=False, shuffle=False, type='DefaultSampler'))
train_pipeline = [
    dict(type='LoadVideo'),
    dict(type='VideoToTensor'),
    dict(size=88, type='RandomCrop'),
    dict(type='Grayscale'),
    dict(key='video', stride=25, type='AdaptiveTimeMask', window=10),
    dict(mean=0.421, std=0.165, type='Normalize'),
    dict(
        modality='video',
        tokenizer=dict(
            model_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
            type='SentencePiece',
            units_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
        ),
        type='PackInputs',
        with_text=False),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_sampler=dict(
        max_frames=2000, shuffle=False, type='ByFrameCountBatchSampler'),
    batch_size=1,
    collate_fn=dict(type='pad_collate'),
    dataset=dict(
        ann_file=
        '/public/dataset/LRS3_preprocessed/labels/lrs3_test_transcript_lengths_seg16s.csv',
        data_root='/public/dataset/LRS3_preprocessed',
        modality='video',
        pipeline=[
            dict(type='LoadVideo'),
            dict(type='VideoToTensor'),
            dict(size=88, type='CenterCrop'),
            dict(type='Grayscale'),
            dict(mean=0.421, std=0.165, type='Normalize'),
            dict(
                modality='video',
                tokenizer=dict(
                    model_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
                    type='SentencePiece',
                    units_path=
                    '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
                ),
                type='PackInputs',
                with_text=True),
        ],
        tokenizer=dict(
            model_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
            type='SentencePiece',
            units_path=
            '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'
        ),
        type='AVSRDataset',
        with_text=True),
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(round_up=False, shuffle=False, type='DefaultSampler'))
val_evaluator = dict(type='LossMetric')
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='Visualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend'),
    ])
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/vsr_lrs3_23h'
