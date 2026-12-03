# AVSR（audiovisual）模型：视觉/音频各一套 Conformer（官方 lightning_av.py 结构），
# 两个 768 维输出 concat 成 1536 → MLP(8192, BatchNorm) → 768。
# ---- 服务器路径（按实际部署填）----
model_spm_dir = '/public2/yijun-qian/AutoAVSR_Replication/spm/unigram'
model_tokenizer = dict(
    type='SentencePiece',
    model_path=f'{model_spm_dir}/unigram5000.model',
    units_path=f'{model_spm_dir}/unigram5000_units.txt')
# 官方 unigram5000_units.txt 实际是 5047 个 piece（id 1..5047），
# token_list = blank + 5047 + eos，所以是 5049（eos=5048）
model_vocab_size = 5049

model = dict(
    type='AutoAVSR',
    modality='audiovisual',
    vocab_size=model_vocab_size,
    visual_backbone=dict(type='VisualResNet18', relu_type='swish'),
    visual_projector=dict(
        type='LinearProjector', in_features=512, out_features=768),
    visual_encoder=dict(
        type='ConformerEncoder',
        attention_dim=768,
        attention_heads=12,
        linear_units=3072,
        num_blocks=12,
        cnn_module_kernel=31,
        dropout_rate=0.1,
        positional_dropout_rate=0.1,
        attention_dropout_rate=0.1),
    audio_backbone=dict(type='AudioResNet18', relu_type='swish'),
    audio_projector=dict(
        type='LinearProjector', in_features=512, out_features=768),
    audio_encoder=dict(
        type='ConformerEncoder',
        attention_dim=768,
        attention_heads=12,
        linear_units=3072,
        num_blocks=12,
        cnn_module_kernel=31,
        dropout_rate=0.1,
        positional_dropout_rate=0.1,
        attention_dropout_rate=0.1),
    fusion=dict(
        type='MLPFusion',
        in_features=1536,
        hidden_features=8192,
        out_features=768,
        norm='bn'),
    decoder=dict(
        type='TransformerDecoder',
        vocab_size=model_vocab_size,
        attention_dim=768,
        attention_heads=12,
        linear_units=3072,
        num_layers=6,
        dropout_rate=0.1),
    head=dict(
        type='CTCAttentionHead',
        vocab_size=model_vocab_size,
        encoder_dim=768,
        ctc_weight=0.1,
        label_smoothing=0.1),
    decode=dict(
        beam_size=40, ctc_weight=0.1, max_len_ratio=1.0,
        length_bonus=0.0, ctc_candidate_size=40),
    tokenizer=model_tokenizer,
)
