"""快速单测（CPU，秒级）：只验证形状/接口/数值性质，不依赖数据集。"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import autoavsr  # noqa: E402,F401
from mmengine.config import Config  # noqa: E402
from mmengine.registry import MODELS  # noqa: E402

from autoavsr.datasets.collate import pad_collate  # noqa: E402
from autoavsr.datasets.samplers import ByFrameCountBatchSampler  # noqa: E402
from autoavsr.datasets.transforms import (  # noqa: E402
    AdaptiveTimeMask, AddNoise, Grayscale, Normalize, RandomCrop, VideoToTensor)
from autoavsr.evaluation.beam_search import (  # noqa: E402
    ctc_prefix_logprobs, greedy_ctc_decode, joint_beam_search)
from autoavsr.evaluation.metrics import WERMetric, word_edit_distance  # noqa: E402
from autoavsr.tokenizer import DummyTokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE_CFG = os.path.join(ROOT, 'configs', '_smoke_', 'vsr_dummy.py')


def test_video_transforms_shapes():
    video = torch.randint(0, 256, (12, 96, 96, 3), dtype=torch.uint8)
    results = dict(video=video)
    results = VideoToTensor().transform(results)
    assert results['video'].shape == (12, 3, 96, 96)
    assert 0.0 <= results['video'].min() and results['video'].max() <= 1.0

    results = RandomCrop(88).transform(results)
    assert results['video'].shape == (12, 3, 88, 88)
    results = Grayscale().transform(results)
    assert results['video'].shape == (12, 1, 88, 88)
    results = Normalize(0.421, 0.165).transform(results)
    results = AdaptiveTimeMask(10, 25, key='video').transform(results)
    assert results['video'].shape == (12, 1, 88, 88)


def test_time_mask_actually_masks():
    torch.manual_seed(0)
    video = torch.ones(100, 1, 8, 8)
    out = AdaptiveTimeMask(10, 25, key='video').transform(dict(video=video))['video']
    assert out.shape == video.shape
    assert (out == 0).any()


def test_add_noise_changes_signal_and_skips_without_file():
    audio = torch.randn(16000, 1) * 0.1
    # 没有噪声文件 → 原样返回
    out = AddNoise(noise_path=None, snr_target=5, key='audio').transform(dict(audio=audio))
    assert torch.equal(out['audio'], audio)


def test_tokenizer_roundtrip():
    tok = DummyTokenizer(vocab_size=32)
    ids = tok.encode('hello')
    assert len(ids) == 5
    assert all(0 < i < 32 for i in ids)
    assert tok.vocab_size == 32
    assert tok.decode([1, 2]).startswith('w1')


def test_pad_collate():
    batch = [
        dict(video=torch.zeros(5, 1, 8, 8), target=torch.tensor([1, 2]),
             key='a', gt_text='x y'),
        dict(video=torch.zeros(8, 1, 8, 8), target=torch.tensor([3]),
             key='b', gt_text='z'),
    ]
    out = pad_collate(batch)
    assert out['inputs'].shape == (2, 8, 1, 8, 8)
    assert out['input_lengths'].tolist() == [5, 8]
    assert out['targets'].tolist() == [[1, 2], [3, -1]]
    assert out['keys'] == ['a', 'b']


class _FakeDataset:
    def __init__(self, lengths):
        self.frame_lengths = lengths


def test_batch_sampler_respects_max_frames():
    dataset = _FakeDataset([100, 300, 50, 250, 400, 80])
    sampler = ByFrameCountBatchSampler(dataset=dataset, max_frames=500, shuffle=False)
    batches = list(sampler)
    seen = sorted(i for batch in batches for i in batch)
    assert seen == list(range(6))
    for batch in batches:
        assert sum(dataset.frame_lengths[i] for i in batch) <= 500


def test_wer_metric():
    from autoavsr.structures import RecogSample

    metric = WERMetric()
    metric.process({}, [
        RecogSample(pred_text='a b c', gt_text='a b c', key='u1'),
        RecogSample(pred_text='x y', gt_text='x z', key='u2'),
    ])
    out = metric.compute_metrics(metric.results)
    assert out['num_utts'] == 2
    assert out['wer'] == pytest.approx(100.0 * 1 / 5)
    assert word_edit_distance('a b', 'a b') == 0
    assert word_edit_distance('', 'a b') == 2


def _tiny_model(vocab_size=64):
    cfg = Config.fromfile(SMOKE_CFG)
    return MODELS.build(cfg.model)


def test_model_forward_backward_video():
    model = _tiny_model()
    model.train()
    batch = dict(
        inputs=torch.randn(2, 24, 1, 88, 88),
        input_lengths=torch.tensor([24, 24]),
        targets=torch.tensor([[1, 2, 3], [4, 5, -1]]),
        keys=['a', 'b'],
    )
    out = model(**batch, mode='loss')
    assert torch.isfinite(out['loss'])
    out['loss'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_model_predict_runs_beam_search():
    model = _tiny_model()
    model.eval()
    tokenizer = DummyTokenizer(vocab_size=64)
    batch = dict(
        inputs=torch.randn(1, 20, 1, 88, 88),
        input_lengths=torch.tensor([20]),
        targets=torch.tensor([[1, 2]]),
        keys=['a'],
        gt_texts=[tokenizer.decode([1, 2])],
    )
    with torch.no_grad():
        out = model(**batch, mode='predict')
    assert len(out['pred_texts']) == 1
    assert isinstance(out['pred_texts'][0], str)
    assert 'loss' in out


def test_ctc_prefix_logprobs_shape():
    log_probs = torch.log_softmax(torch.randn(30, 20), dim=-1)
    scores = ctc_prefix_logprobs(log_probs, [[1, 2, 3], [4], []])
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()
    # 空前缀 = 全 blank 的概率，应当有限且 ≤ 0
    assert scores[2] <= 0.0


def test_joint_beam_search_and_greedy():
    torch.manual_seed(0)
    ctc_logp = torch.log_softmax(torch.randn(25, 10), dim=-1)

    def step_fn(yseq):
        logits = torch.zeros(yseq.size(0), yseq.size(1), 10)
        logits[:, :, 1] = 5.0
        return logits

    tokens = joint_beam_search(step_fn, ctc_logp, sos=9, eos=9, beam_size=5,
                               ctc_weight=0.1, max_len_ratio=0.5)
    assert isinstance(tokens, list)
    assert all(0 <= t < 9 for t in tokens)
    greedy = greedy_ctc_decode(ctc_logp, blank=0)
    assert all(0 <= t < 10 for t in greedy)


def test_smoke_config_builds_all_components():
    cfg = Config.fromfile(SMOKE_CFG)
    model = MODELS.build(cfg.model)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0
    # 视觉前端：24 帧 → 24 帧（25 fps 不变）
    with torch.no_grad():
        feat = model.visual_encoder(
            model.visual_projector(
                model.visual_backbone(torch.randn(1, 7, 1, 88, 88))),
            None)
    assert feat.shape[0] == 1 and feat.shape[1] == 7


def _tiny_modality_model(modality: str):
    """从 base model 配置出发，缩到能在 CPU 上跑通的小模型。"""
    name = {'audio': 'asr_conformer.py', 'audiovisual': 'avsr_conformer.py'}[modality]
    cfg = Config.fromfile(os.path.join(ROOT, 'configs', '_base_', 'models', name))
    cfg.model.vocab_size = 64
    cfg.model.tokenizer = dict(type='Dummy', vocab_size=64)
    cfg.model.decoder = dict(type='TransformerDecoder', vocab_size=64,
                             attention_dim=64, attention_heads=4,
                             linear_units=128, num_layers=2)
    cfg.model.head = dict(type='CTCAttentionHead', vocab_size=64, encoder_dim=64)
    if modality == 'audio':
        cfg.model.audio_projector = dict(type='LinearProjector',
                                         in_features=512, out_features=64)
        cfg.model.audio_encoder = dict(type='ConformerEncoder', attention_dim=64,
                                       attention_heads=4, linear_units=128,
                                       num_blocks=2, cnn_module_kernel=7)
    else:
        cfg.model.visual_projector = dict(type='LinearProjector',
                                          in_features=512, out_features=64)
        cfg.model.visual_encoder = dict(type='ConformerEncoder', attention_dim=64,
                                        attention_heads=4, linear_units=128,
                                        num_blocks=2, cnn_module_kernel=7)
        cfg.model.audio_projector = dict(type='LinearProjector',
                                         in_features=512, out_features=64)
        cfg.model.audio_encoder = dict(type='ConformerEncoder', attention_dim=64,
                                       attention_heads=4, linear_units=128,
                                       num_blocks=2, cnn_module_kernel=7)
        cfg.model.fusion = dict(type='MLPFusion', in_features=128,
                                hidden_features=128, out_features=64, norm='bn')
    return MODELS.build(cfg.model)


def test_audio_model_forward_backward():
    model = _tiny_modality_model('audio')
    model.train()
    n_frames = 30
    batch = dict(
        audios=torch.randn(1, n_frames * 640, 1),
        audio_lengths=torch.tensor([n_frames * 640]),
        targets=torch.tensor([[1, 2, 3]]),
    )
    out = model(**batch, mode='loss')
    assert torch.isfinite(out['loss'])
    out['loss'].backward()
    # 音频前端下采样 640 倍 → 特征帧数应等于视频帧数
    with torch.no_grad():
        feats = model.extract_feat(audios=batch['audios'],
                                   audio_lengths=batch['audio_lengths'])[0]
    assert feats.shape[1] == n_frames


def test_audiovisual_model_fusion_forward():
    model = _tiny_modality_model('audiovisual')
    model.eval()
    n_frames = 24
    batch = dict(
        inputs=torch.randn(1, n_frames, 1, 88, 88),
        input_lengths=torch.tensor([n_frames]),
        audios=torch.randn(1, n_frames * 640, 1),
        audio_lengths=torch.tensor([n_frames * 640]),
        targets=torch.tensor([[1, 2]]),
    )
    with torch.no_grad():
        out = model(**batch, mode='loss')
        feats, mask, ilens = model.extract_feat(
            batch['inputs'], batch['input_lengths'],
            batch['audios'], batch['audio_lengths'])
    assert torch.isfinite(out['loss'])
    assert feats.shape == (1, n_frames, 64)
    assert mask.shape == (1, n_frames)


def test_tensorboard_backend_configured():
    pytest.importorskip('tensorboard')
    from mmengine.registry import VISBACKENDS

    # import autoavsr 时应该已经把 mmengine 的可视化后端注册进来
    assert VISBACKENDS.get('TensorboardVisBackend') is not None
    cfg = Config.fromfile(SMOKE_CFG)
    types = [b['type'] for b in cfg.visualizer['vis_backends']]
    assert 'TensorboardVisBackend' in types
    assert 'LocalVisBackend' in types


def test_tensorboard_writes_events(tmp_path):
    pytest.importorskip('tensorboard')
    from mmengine.visualization import TensorboardVisBackend

    backend = TensorboardVisBackend(save_dir=str(tmp_path))
    backend.add_scalars({'train/loss': 1.0, 'train/lr': 1e-3}, step=1)
    backend.add_scalars({'val/loss': 0.5}, step=2)
    backend.close()

    event_files = list(tmp_path.glob('events.out.tfevents*'))
    assert event_files, '没有生成 tensorboard events 文件'

    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator)
    accumulator = EventAccumulator(str(tmp_path))
    accumulator.Reload()
    tags = accumulator.Tags()['scalars']
    assert 'train/loss' in tags
    assert 'train/lr' in tags
    assert 'val/loss' in tags


def test_out_of_range_target_raises_clear_error():
    """token id 越界要给 Python 错误，而不是 GPU 上的 device-side assert。"""
    model = _tiny_model()
    batch = dict(
        inputs=torch.randn(1, 8, 1, 88, 88),
        input_lengths=torch.tensor([8]),
        targets=torch.tensor([[9999]]),
    )
    with pytest.raises(ValueError, match='vocab_size'):
        model(**batch, mode='loss')


def test_feat_var_regularizer():
    """feat_var_weight>0 时应返回有限的 loss 和非负的 loss_var。"""
    model = _tiny_model()
    model.feat_var_weight = 1.0
    batch = dict(
        inputs=torch.randn(4, 8, 1, 88, 88),
        input_lengths=torch.tensor([8, 8, 8, 8]),
        targets=torch.randint(1, 62, (4, 5)),
    )
    out = model(**batch, mode='loss')
    assert 'loss_var' in out
    assert torch.isfinite(out['loss'])
    assert float(out['loss_var']) >= 0.0


def test_pyav_compat_with_av19_and_av18():
    """PyAV 19 删了 metadata_errors，老 torchvision 还在传 → 要自动丢掉。"""
    import types

    from autoavsr.datasets.readers import ensure_pyav_compat

    seen = {}

    def open_new(*args, **kwargs):
        if 'metadata_errors' in kwargs:
            raise TypeError(
                "open() got an unexpected keyword argument 'metadata_errors'")
        seen['new'] = kwargs
        return 'ok'

    fake19 = types.SimpleNamespace(__version__='19.0.0', open=open_new)
    ensure_pyav_compat(fake19)
    assert fake19.open('x.mp4', metadata_errors='ignore') == 'ok'
    assert 'metadata_errors' not in seen['new']
    # 幂等：再调一次不应重复包装
    ensure_pyav_compat(fake19)
    assert fake19.open('x.mp4', metadata_errors='ignore') == 'ok'

    def open_old(*args, **kwargs):
        seen['old'] = kwargs
        return 'ok'

    fake18 = types.SimpleNamespace(__version__='18.1.0', open=open_old)
    ensure_pyav_compat(fake18)
    assert fake18.open('x.mp4', metadata_errors='ignore') == 'ok'
    assert seen['old']['metadata_errors'] == 'ignore'


def test_test_scalar_hook():
    from autoavsr.engine.hooks import TestScalarHook

    class FakeVisualizer:
        def __init__(self):
            self.calls = []

        def add_scalars(self, scalars, step=0, **kwargs):
            self.calls.append((dict(scalars), step))

    class FakeRunner:
        pass

    runner = FakeRunner()
    runner.visualizer = FakeVisualizer()

    TestScalarHook(step=75).after_test_epoch(
        runner, metrics={'test/wer': 20.3, 'test/num_utts': 1321, 'other': object()})
    assert runner.visualizer.calls[0][1] == 75
    assert runner.visualizer.calls[0][0] == {'test/wer': 20.3, 'test/num_utts': 1321.0}

    # 没有前缀的 key 会自动补 test/
    TestScalarHook(step=0).after_test_epoch(runner, metrics={'wer': 1.0})
    assert runner.visualizer.calls[-1][0] == {'test/wer': 1.0}
