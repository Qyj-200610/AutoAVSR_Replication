# 表 5（babble 列）的 AVSR 评测：改 `noise_snr` 跑不同噪声档位。
#   12.5 / 7.5 / 2.5 / -2.5 / -7.5  (dB)
# ⚠️ 仓库只有 babble 噪声；pink/white 两列需要自己补噪声文件（见复现指南 §6）。
_base_ = ['./avsr_lrs3_eval.py']

noise_snr = -7.5

test_dataloader = dict(
    dataset=dict(
        pipeline=[
            dict(type='LoadVideo'),
            dict(type='LoadAudio'),
            dict(type='CutOrPadAudio', rate_ratio=640),
            dict(type='VideoToTensor'),
            dict(type='CenterCrop', size=88),
            dict(type='Grayscale'),
            dict(type='Normalize', mean=0.421, std=0.165),
            dict(type='AddNoise',
                 noise_path='/public2/yijun-qian/AutoAVSR_Replication/datamodule/babble_noise.wav',
                 snr_target=noise_snr),
            dict(type='LayerNorm', key='audio'),
            dict(type='PackInputs',
                 tokenizer=dict(
                     type='SentencePiece',
                     model_path='/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000.model',
                     units_path='/public2/yijun-qian/AutoAVSR_Replication/spm/unigram/unigram5000_units.txt'),
                 with_text=True,
                 modality='audiovisual'),
        ]))

# ---- 服务器路径（按实际部署填）----
work_dir = '/public2/yijun-qian/AutoAVSR_Replication/work_dirs/avsr_lrs3_noise'
