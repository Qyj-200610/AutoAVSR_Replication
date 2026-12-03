# ASR（audio-only）模型：1D-ResNet18 → 512 → Linear(512→768)
#   → 12x Conformer → Transformer decoder(6) + CTC，参数量 ≈ 243 M。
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
    modality='audio',
    vocab_size=model_vocab_size,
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
