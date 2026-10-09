import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddalfnet import DDALFNet  # noqa: E402
from ddalfnet.data import find_pairs, split_train_val  # noqa: E402
from ddalfnet.losses import distribution_loss  # noqa: E402
from ddalfnet.models import LaplacianSplit, histogram, rgb_to_ycbcr, specify, ycbcr_to_rgb  # noqa: E402
from ddalfnet.models.tone import apply_cdf, apply_quantile, cdf_knots  # noqa: E402


def test_ycbcr_round_trip():
    x = torch.rand(2, 3, 17, 23)
    assert torch.allclose(ycbcr_to_rgb(rgb_to_ycbcr(x)), x, atol=1e-5)


def test_black_stays_black():
    black = torch.zeros(1, 3, 4, 4)
    assert ycbcr_to_rgb(rgb_to_ycbcr(black)).abs().max() < 1e-6


def test_laplacian_bands_sum_to_input():
    y = torch.rand(2, 1, 40, 57)
    bands = LaplacianSplit(num_bands=3)(y)
    assert len(bands) == 3
    assert torch.allclose(sum(bands), y, atol=1e-6)


def test_specification_towards_own_histogram_is_identity():
    base = torch.rand(2, 1, 64, 64) * 0.3
    out = specify(base, histogram(base, 64) + 1e-6)
    assert torch.allclose(out, base, atol=1e-4)


def test_tone_curve_is_monotone_and_differentiable():
    base = torch.rand(2, 1, 32, 32) * 0.2
    target = torch.softmax(torch.randn(2, 64), dim=1).requires_grad_()
    v = torch.linspace(0, 1, 500).view(1, 1, 1, -1).repeat(2, 1, 1, 1)
    curve = apply_quantile(apply_cdf(v, cdf_knots(histogram(base, 64) + 1e-6)), cdf_knots(target))
    assert (curve.diff(dim=-1) >= -1e-6).all()
    specify(base, target).mean().backward()
    assert target.grad.abs().sum() > 0


def test_distribution_loss_zero_for_matching_distribution():
    base = torch.rand(1, 1, 32, 32)
    assert distribution_loss(histogram(base, 64) + 1e-6, base) < 1e-4


@pytest.mark.parametrize('size', [(5, 7), (67, 93), (128, 128)])
def test_model_any_size(size):
    model = DDALFNet().eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, *size))
    assert out['output'].shape == (1, 3, *size)
    assert out['output'].min() >= 0 and out['output'].max() <= 1
    assert torch.allclose(out['target_dist'].sum(1), torch.ones(1))


def test_chroma_split_reduces_to_plain_model_when_all_gains_are_one():
    """With a zero head, every gain is exactly 1 and every correction 0: splitting
    chroma into base + detail bands must then give the same output."""
    torch.manual_seed(0)
    plain = DDALFNet().eval()
    split = DDALFNet(chroma_split=True).eval()
    state = split.state_dict()
    for k, v in plain.state_dict().items():
        state[k] = v.clone() if state[k].shape == v.shape else state[k]
    split.load_state_dict(state)
    with torch.no_grad():
        for m in (plain, split):
            m.local.head.weight.zero_()
        split.local.head.bias[:plain.local.head.bias.numel()] = plain.local.head.bias
        x = torch.rand(1, 3, 48, 64)
        assert torch.allclose(plain(x)['output'], split(x)['output'], atol=1e-5)


def test_find_pairs_rejects_unmatched(tmp_path):
    for folder in ('low', 'high'):
        (tmp_path / folder).mkdir()
    img = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
    img.save(tmp_path / 'low' / 'a.png')
    img.save(tmp_path / 'high' / 'a.png')
    assert len(find_pairs(str(tmp_path), 'low', 'high')) == 1
    img.save(tmp_path / 'low' / 'b.png')
    with pytest.raises(ValueError):
        find_pairs(str(tmp_path), 'low', 'high')


def test_find_pairs_handles_lolv2_prefixes(tmp_path):
    for folder in ('Low', 'Normal'):
        (tmp_path / folder).mkdir()
    img = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
    for i in (1, 2):
        img.save(tmp_path / 'Low' / f'low{i:05d}.png')
        img.save(tmp_path / 'Normal' / f'normal{i:05d}.png')
    pairs = find_pairs(str(tmp_path), 'Low', 'Normal')
    assert [(os.path.basename(a), os.path.basename(b)) for a, b in pairs] == [
        ('low00001.png', 'normal00001.png'), ('low00002.png', 'normal00002.png')]


def test_validation_split_is_fixed_and_disjoint():
    pairs = [(f'l{i}', f'h{i}') for i in range(100)]
    train, val = split_train_val(pairs, 0.05, seed=0)
    assert len(val) == 5 and not set(train) & set(val)
    assert split_train_val(pairs, 0.05, seed=0) == (train, val)


def test_global_targets_identity_pair():
    """If the ground truth equals the input, the targets are the identity."""
    torch.manual_seed(0)
    model = DDALFNet().eval()
    x = torch.rand(2, 3, 64, 80) * 0.5
    t = model.global_targets(x, x)
    assert torch.allclose(t['chroma_matrix'], torch.eye(2).expand(2, 2, 2), atol=0.02)
    assert t['chroma_offset'].abs().max() < 0.01
    with torch.no_grad():
        out = model(x, teacher=t)
    assert (out['base_out'] - out['base']).abs().mean() < 0.01


def test_global_targets_recover_known_chroma_transform():
    torch.manual_seed(0)
    model = DDALFNet().eval()
    x = torch.rand(1, 3, 64, 64)
    ycc = rgb_to_ycbcr(x)
    a = torch.tensor([[1.2, 0.1], [-0.05, 0.9]])
    c = torch.einsum('ij,bjhw->bihw', a, ycc[:, 1:] - 0.5) + 0.03
    gt = ycbcr_to_rgb(torch.cat([ycc[:, :1], c + 0.5], 1))   # same luminance -> gain ~ 1
    t = model.global_targets(x, gt, ridge=1e-6)
    assert torch.allclose(t['chroma_matrix'][0], a, atol=0.03)
    assert torch.allclose(t['chroma_offset'][0], torch.full((2,), 0.03), atol=0.01)


def test_teacher_forcing_matches_target_distribution():
    torch.manual_seed(0)
    model = DDALFNet().eval()
    x, gt = torch.rand(1, 3, 96, 96) * 0.1, torch.rand(1, 3, 96, 96) * 0.6 + 0.2
    t = model.global_targets(x, gt)
    with torch.no_grad():
        out = model(x, teacher=t)
    from ddalfnet.losses import distribution_loss
    gt_base = model.split(rgb_to_ycbcr(gt)[:, :1])[-1]
    assert distribution_loss(histogram(out['base_out'], 64) + 1e-6, gt_base) < 0.02


def test_detached_predictor_gets_no_image_gradient():
    torch.manual_seed(0)
    model = DDALFNet()
    x, gt = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    t = model.global_targets(x, gt)
    t['mask'] = torch.tensor([True, False])
    out = model(x, teacher=t, detach_predictor=True)
    out['output'].mean().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in model.predictor.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.local.parameters())


def test_teacher_forcing_anneal_schedule():
    from ddalfnet.engine.trainer import Trainer
    t = Trainer.__new__(Trainer)
    t.teacher_forcing, t.teacher_forcing_anneal, t.epochs = 0.5, 0.5, 100
    assert t.teacher_forcing_prob(0) == 0.5
    assert abs(t.teacher_forcing_prob(25) - 0.25) < 1e-9
    assert t.teacher_forcing_prob(50) == 0.0 and t.teacher_forcing_prob(99) == 0.0
    t.teacher_forcing_anneal = 0.0
    assert t.teacher_forcing_prob(99) == 0.5


def test_tile_histograms_single_tile_equals_global():
    from ddalfnet.models.tone import tile_histograms
    v = torch.rand(2, 1, 40, 60)
    assert torch.allclose(tile_histograms(v, 1, 1, 64)[:, 0], histogram(v, 64), atol=1e-6)


def test_local_specify_single_tile_equals_global_and_identity():
    from ddalfnet.models.tone import local_specify, tile_histograms
    base = torch.rand(2, 1, 48, 64) * 0.3
    target = torch.softmax(torch.randn(2, 64), 1)
    assert torch.allclose(local_specify(base, target[:, None], 1, 1), specify(base, target), atol=1e-5)
    own = tile_histograms(base, 3, 4, 64) + 1e-6
    assert (local_specify(base, own, 3, 4) - base).abs().max() < 1e-3


def test_local_specify_monotone_per_pixel():
    """Raising the base value everywhere must never lower the output anywhere."""
    from ddalfnet.models.tone import local_specify
    torch.manual_seed(0)
    base = torch.rand(1, 1, 64, 96) * 0.4
    target = torch.softmax(torch.randn(1, 6, 64), -1)
    # same tile histograms for both inputs: shift only inside one bin-free direction via fixed CDFs
    from ddalfnet.models.tone import tile_histograms, cdf_knots, apply_cdf, apply_quantile, interpolation_weights
    in_knots = cdf_knots((tile_histograms(base, 2, 3, 64) + 1e-6).reshape(6, 64))
    tgt_knots = cdf_knots(target.reshape(6, 64))
    wts = interpolation_weights(64, 96, 2, 3, base.device, base.dtype)
    def f(v):
        m = apply_quantile(apply_cdf(v.expand(1, 6, 64, 96).reshape(6, 1, 64, 96), in_knots), tgt_knots).view(1, 6, 64, 96)
        return (wts[None] * m).sum(1)
    assert (f(base + 0.05) - f(base) >= -1e-6).all()


def test_tiled_model_shapes_teacher_and_loss():
    from ddalfnet.losses import distribution_loss
    torch.manual_seed(0)
    model = DDALFNet(tile_size=32)
    x, gt = torch.rand(2, 3, 64, 96) * 0.2, torch.rand(2, 3, 64, 96)
    out = model(x)
    assert out['grid'] == (2, 3) and out['target_dist'].shape == (2, 6, 64)
    t = model.global_targets(x, gt)
    assert t['target_dist'].shape == (2, 6, 64)
    t['mask'] = torch.tensor([True, False])
    out = model(x, teacher=t, detach_predictor=True)
    gt_base = model.split(rgb_to_ycbcr(gt)[:, :1])[-1]
    loss = distribution_loss(out['target_dist'], gt_base, out['grid'])
    loss.backward()
    assert model.predictor.tile_head[0].weight.grad.abs().sum() > 0
    with torch.no_grad():
        assert model(torch.rand(1, 3, 37, 53))['output'].shape == (1, 3, 37, 53)


def test_global_model_state_dict_unchanged_by_tiling_code():
    keys = set(DDALFNet().state_dict())
    assert not any('tile_head' in k for k in keys)


def test_lit_local_input_runs_and_trains():
    torch.manual_seed(0)
    model = DDALFNet(local_input='lit')
    x = torch.rand(2, 3, 40, 56) * 0.1
    out = model(x)
    assert out['output'].shape == (2, 3, 40, 56)
    out['output'].mean().backward()
    assert model.local.encoder1[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        DDALFNet(local_input='other')


def test_predictor_options_shapes_and_default_state_dict():
    torch.manual_seed(0)
    default_keys = set(DDALFNet().state_dict())
    assert set(DDALFNet(predictor_keep_aspect=True, predictor_size=128).state_dict()) == default_keys
    model = DDALFNet(predictor_size=192, predictor_width=48, predictor_keep_aspect=True, predictor_extra_blocks=1)
    for shape in [(1, 3, 40, 96), (1, 3, 96, 40)]:
        out = model(torch.rand(*shape) * 0.1)
        assert out['output'].shape == shape
        assert torch.allclose(out['target_dist'].sum(-1), torch.ones(1))


def test_ema_tracks_weights_and_resumes(tmp_path):
    from ddalfnet.engine.trainer import Trainer
    torch.manual_seed(0)
    model = DDALFNet()
    batch = {'low': torch.rand(2, 3, 32, 32) * 0.1, 'high': torch.rand(2, 3, 32, 32)}
    config = {'training': {'epochs': 1, 'lr': 1e-3, 'warmup_steps': 1, 'ema_decay': 0.5},
              'loss': {'lpips': 0.0}}
    trainer = Trainer(model, [batch], None, config, str(tmp_path), device='cpu')
    before = [p.clone() for p in trainer.ema.parameters()]
    trainer.train_epoch(0)
    moved = [e for e, b, p in zip(trainer.ema.parameters(), before, model.parameters()) if not torch.equal(e, b)]
    assert moved   # EMA follows the trained weights ...
    assert any(not torch.equal(e, p) for e, p in zip(trainer.ema.parameters(), model.parameters()))  # ... with lag
    trainer.save('latest.pth', 0)
    other = Trainer(DDALFNet(), [batch], None, config, str(tmp_path), device='cpu')
    other.resume(str(tmp_path / 'latest.pth'))
    for a, b in zip(other.model.parameters(), model.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(other.ema.parameters(), trainer.ema.parameters()):
        assert torch.equal(a, b)


def test_exposure_refine_starts_as_identity_and_learns():
    torch.manual_seed(0)
    refined = DDALFNet(exposure_refine=True)
    plain = DDALFNet()
    plain.load_state_dict({k: v for k, v in refined.state_dict().items() if 'exposure_head' not in k})
    x = torch.rand(2, 3, 40, 56) * 0.1
    out = refined(x)
    assert torch.allclose(out['output'], plain(x)['output'], atol=1e-6)
    assert torch.allclose(out['exposure'], torch.ones(2))
    out['output'].mean().backward()
    assert refined.local.exposure_head.bias.grad.abs() > 0
    assert set(plain.state_dict()) == set(DDALFNet().state_dict())


def test_soft_histogram_is_normalised_and_differentiable():
    from ddalfnet.models.tone import soft_histogram
    v = torch.rand(2, 1, 8, 8, requires_grad=True)
    h = soft_histogram(v, 64)
    assert h.shape == (2, 64) and torch.allclose(h.sum(1), torch.ones(2))
    (h * torch.arange(64.)).sum().backward()
    assert v.grad.abs().sum() > 0


def test_dense_predictor_model_and_loss():
    from ddalfnet.losses import EnhancementLoss
    torch.manual_seed(0)
    model = DDALFNet(predictor_mode='dense')
    x, y = torch.rand(2, 3, 64, 96) * 0.1, torch.rand(2, 3, 64, 96)
    out = model(x)
    assert out['output'].shape == x.shape
    assert out['illum_map'].shape == (2, 1, 4, 6)          # 1/16 of the input
    assert torch.allclose(out['target_dist'].sum(-1), torch.ones(2))
    terms = EnhancementLoss(model.split, lpips=0.0, dense=1.0)(out, y)
    assert 'dense' in terms
    terms['dense'].backward()
    assert model.predictor.map_head[-1].bias.grad.abs() > 0
    with pytest.raises(ValueError):
        DDALFNet(predictor_mode='other')
    assert set(DDALFNet().state_dict()) == set(DDALFNet(predictor_mode='hist').state_dict())


@pytest.mark.parametrize('mode', ['affine', 'monotone'])
def test_photometric_align_recovers_global_distortion_and_passes_gradient(mode):
    from ddalfnet.losses import photometric_align
    torch.manual_seed(0)
    target = F.avg_pool2d(torch.rand(2, 3, 64, 64), 5, 1, 2) * 0.8 + 0.1     # smooth, in-gamut
    pred = (0.55 * target + 0.02).requires_grad_(True)                           # global photometric distortion
    aligned = photometric_align(pred, target, mode)
    assert aligned.shape == target.shape
    assert (aligned - target).abs().mean() < (pred - target).abs().mean() * 0.1
    aligned.sum().backward()
    assert pred.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        photometric_align(pred, target, 'other')


def test_pal_term_in_loss():
    from ddalfnet.losses import EnhancementLoss
    model = DDALFNet()
    x, y = torch.rand(2, 3, 32, 32) * 0.1, torch.rand(2, 3, 32, 32)
    for mode in ('affine', 'monotone'):
        terms = EnhancementLoss(model.split, lpips=0.0, pal=0.6, pal_mode=mode)(model(x), y)
        assert 'pal' in terms and torch.isfinite(terms['total'])


@pytest.mark.parametrize('kwargs', [dict(gain_transfer=False), dict(chroma_transform=False),
                                    dict(predictor_mode='curve'), dict(num_bands=1)])
def test_component_ablations_run_and_train(kwargs):
    from ddalfnet.losses import EnhancementLoss
    torch.manual_seed(0)
    model = DDALFNet(**kwargs)
    x, y = torch.rand(2, 3, 48, 64) * 0.1, torch.rand(2, 3, 48, 64)
    out = model(x)
    assert out['output'].shape == x.shape and torch.isfinite(out['output']).all()
    assert torch.allclose(out['target_dist'].sum(-1), torch.ones(2), atol=1e-5)
    EnhancementLoss(model.split, lpips=0.0)(out, y)['total'].backward()
    assert model.local.head.weight.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.global_targets(x, y)   # closed-form targets still computable


def test_ablation_defaults_leave_model_unchanged():
    assert set(DDALFNet().state_dict()) == set(DDALFNet(gain_transfer=True, chroma_transform=True).state_dict())


def test_plugin_front_end_identity_and_shapes():
    """With the input's own distribution, an identity chroma transform and no offset, the front-end returns the
    input; its outputs keep the input size for sizes that are not multiples of 4."""
    from ddalfnet.models.plugin import GlobalFrontEnd
    from ddalfnet.models import histogram, rgb_to_ycbcr
    torch.manual_seed(0)
    front = GlobalFrontEnd().eval()
    x = torch.rand(2, 3, 30, 42) * 0.3 + 0.05
    with torch.no_grad():
        out = front(x)
        assert out['pre'].shape == x.shape and out['target_dist'].shape == (2, 64)
        base = front._base(torch.nn.functional.pad(x, (0, 2, 0, 2), mode='replicate'))
        teacher = {'target_dist': histogram(base, 64) + 1e-6, 'chroma_matrix': torch.eye(2).expand(2, 2, 2),
                   'chroma_offset': torch.zeros(2, 2)}
        same = front(x, teacher)
    assert (same['pre'] - x).abs().max() < 0.02
    loss = front.distribution_loss(front(x), x)
    assert torch.isfinite(loss) and loss > 0


def test_zero_mean_dy_removes_a_constant_luminance_shift():
    """With zero_mean_dy, a constant correction dY (here from the bias of the local head) has no effect: the output
    equals that of the same model without the correction."""
    torch.manual_seed(0)
    a = DDALFNet(zero_mean_dy=True).eval()
    b = DDALFNet().eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        a.local.head.weight[a.num_details + 3].zero_()      # dY = 0.2 tanh(bias), constant over the image
        b.local.head.weight[b.num_details + 3].zero_()
        a.local.head.bias[a.num_details + 3] = 1.0
        b.local.head.bias[b.num_details + 3] = 0.0
        x = torch.rand(1, 3, 30, 42) * 0.3 + 0.05
        assert torch.allclose(a(x)['output'], b(x)['output'], atol=1e-6)
        b.local.head.bias[b.num_details + 3] = 1.0           # without the constraint the shift shows
        assert not torch.allclose(a(x)['output'], b(x)['output'], atol=1e-3)
