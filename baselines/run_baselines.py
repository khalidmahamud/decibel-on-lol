#!/usr/bin/env python
"""Run baselines' official released weights on the LOL test sets and save outputs.

Each method follows its own official test procedure (padding, input range).
Methods whose official evaluation applies test-time adjustments are run both
with them ("official") and without them ("raw"), so the effect is visible.

    python baselines/run_baselines.py --code_root ~/Downloads/DDA-LFNet-baselines \
        --data_root ~/Downloads/Research/Datasets/LLIE_DATASETS --output baseline_outputs

Outputs: <output>/<method>/<dataset>/<low-light filename>.png
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TEST_SETS = {
    'lolv1': 'LOLdataset/eval15/low',
    'lolv2_real': 'LOL-v2/Real_captured/Test/Low',
    # cross-dataset: evaluated with the LOLv1-trained weights
    'lsrw_huawei': 'LSRW/Huawei/low',
    'lsrw_nikon': 'LSRW/Nikon/low',
    'lsrw_huawei_v2': 'LSRW/Huawei/low',
    'lsrw_nikon_v2': 'LSRW/Nikon/low',
    # LOLv2-Real test set with the LOLv1-trained weights: 86 of its 100 inputs are LOLv1 training images, so comparing
    # the seen and unseen inputs with the gap of the LOLv2-trained weights (which saw none of them) measures recall
    'lolv2_real_v1w': 'LOL-v2/Real_captured/Test/Low',
    # unpaired (no reference); LOLv1 weights
    'dicm': 'DICM',
    'lime': 'LIME',
    'mef': 'MEF',
    'npe': '49859913_NPE/NPE',
}
WEIGHTS_FOR = {'lolv1': 'lolv1', 'lolv2_real': 'lolv2_real',
               'lsrw_huawei': 'lolv1', 'lsrw_nikon': 'lolv1',
               'lsrw_huawei_v2': 'lolv2_real', 'lsrw_nikon_v2': 'lolv2_real', 'lolv2_real_v1w': 'lolv1',
               'dicm': 'lolv1', 'lime': 'lolv1', 'mef': 'lolv1', 'npe': 'lolv1'}


def load_image(path):
    return torch.from_numpy(np.array(Image.open(path).convert('RGB'), np.float32) / 255.).permute(2, 0, 1)[None]


def save_image(t, path):
    arr = (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


# Retrained weights (e.g. baselines/retrain) replace the released ones: {method: path}, set by --weights.
WEIGHT_OVERRIDES = {}
# Device for the methods that support it (GLARE, GSAD), set by --device; all other methods run on the CPU.
DEVICE = 'cpu'


def _state(path, key=None):
    ck = torch.load(path, map_location='cpu')
    ck = ck[key] if key and isinstance(ck, dict) and key in ck else ck
    return {k.replace('module.', '', 1): v for k, v in ck.items()}


# ----------------------------------------------------------------------------- Retinexformer
def retinexformer(code_root, dataset):
    """Official: reflect-pad to a multiple of 4, no GT-mean, no self-ensemble."""
    import importlib.util
    repo = os.path.join(code_root, 'Retinexformer')
    # load the architecture file directly; importing the basicsr package pulls in unrelated dependencies
    spec = importlib.util.spec_from_file_location(
        'retinexformer_arch', os.path.join(repo, 'basicsr', 'models', 'archs', 'RetinexFormer_arch.py'))
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)
    RetinexFormer = arch.RetinexFormer
    weights = {'lolv1': 'LOL_v1.pth', 'lolv2_real': 'LOL_v2_real.pth'}[dataset]
    model = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    model.load_state_dict(_state(WEIGHT_OVERRIDES.get('retinexformer') or os.path.join(repo, 'pretrained_weights', weights), 'params'))
    model.eval()

    def run(x):
        h, w = x.shape[-2:]
        ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
        return model(F.pad(x, (0, pw, 0, ph), 'reflect'))[..., :h, :w]
    return {'official': run}


# ----------------------------------------------------------------------------- HVI-CIDNet
def pad8(model, x):
    """Reflect-pad to a multiple of 8 (required by the architecture) and crop back."""
    h, w = x.shape[-2:]
    y = model(F.pad(x, (0, -w % 8, 0, -h % 8), 'reflect'))
    return y[..., :h, :w]


def hvi_cidnet(code_root, dataset):
    """Official eval.py: LOLv1 sets trans.gated (saturation x1.3);
    LOLv2-Real sets trans.gated2 with a per-checkpoint output gain alpha."""
    repo = os.path.join(code_root, 'HVI-CIDNet')
    sys.path.insert(0, repo)
    from net.CIDNet import CIDNet
    variants = {}
    if WEIGHT_OVERRIDES.get('hvi_cidnet'):   # retrained weights (an epoch_*.pth of its train.py): one model, with
        model = CIDNet().eval()               # the official test-time factor of the dataset and without it
        model.load_state_dict(_state(WEIGHT_OVERRIDES['hvi_cidnet']))

        def official(x, m=model):
            if dataset == 'lolv1':
                m.trans.gated, m.trans.gated2 = True, False
            else:
                m.trans.gated, m.trans.gated2, m.trans.alpha = False, True, 0.80
            return pad8(m, x)

        def raw(x, m=model):
            m.trans.gated, m.trans.gated2, m.trans.alpha = False, False, 1.0
            return pad8(m, x)
        return {'official': official, 'raw': raw}
    if dataset == 'lolv1':
        for tag, hub in [('wperc', 'Fediory/HVI-CIDNet-LOLv1-wperc'), ('woperc', 'Fediory/HVI-CIDNet-LOLv1-woperc')]:
            model = CIDNet.from_pretrained(hub).eval()

            def official(x, m=model):
                m.trans.gated, m.trans.gated2 = True, False
                return pad8(m, x)

            def raw(x, m=model):
                m.trans.gated, m.trans.gated2 = False, False
                return pad8(m, x)
            variants[f'{tag}_official'] = official
            variants[f'{tag}_raw'] = raw
    else:
        for tag, hub, alpha in [('bestPSNR', 'Fediory/HVI-CIDNet-LOLv2-real-bestPSNR', 0.80),
                                ('bestSSIM', 'Fediory/HVI-CIDNet-LOLv2-real-bestSSIM', 0.82)]:
            model = CIDNet.from_pretrained(hub).eval()

            def official(x, m=model, a=alpha):
                m.trans.gated, m.trans.gated2, m.trans.alpha = False, True, a
                return pad8(m, x)

            def raw(x, m=model):
                m.trans.gated, m.trans.gated2, m.trans.alpha = False, False, 1.0
                return pad8(m, x)
            variants[f'{tag}_official'] = official
            variants[f'{tag}_raw'] = raw
    return variants


# ----------------------------------------------------------------------------- helpers for other repos
_CLASHING = ('model', 'models', 'utils', 'loss', 'operations', 'genotypes', 'blocks', 'global_net')


def repo_import(path, module):
    """Import `module` from a repo folder; drops cached modules whose names clash between repos."""
    import importlib
    for name in list(sys.modules):
        if name.split('.')[0] in _CLASHING:
            del sys.modules[name]
    sys.path.insert(0, path)
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(path)


def cpu_patches():
    """Official code with hard-coded .cuda() and torch.load without map_location, run on CPU."""
    if not torch.cuda.is_available():
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.nn.Module.cuda = lambda self, *a, **k: self
        if not getattr(torch.Tensor.to, '_cpu', False):
            to = torch.Tensor.to

            def cpu_to(self, *a, **k):   # hard-coded .to('cuda:0') in some official code
                a = tuple('cpu' if str(v).startswith('cuda') else v for v in a)
                if str(k.get('device', '')).startswith('cuda'):
                    k['device'] = 'cpu'
                return to(self, *a, **k)
            cpu_to._cpu = True
            torch.Tensor.to = cpu_to
        if not getattr(torch.load, '_cpu', False):
            load = torch.load

            def cpu_load(*a, **k):
                k.setdefault('map_location', 'cpu')
                k.setdefault('weights_only', False)
                return load(*a, **k)
            cpu_load._cpu = True
            torch.load = cpu_load


def pad_to(x, multiple, fn):
    """Reflect-pad to a multiple, run, crop back to the native size."""
    h, w = x.shape[-2:]
    return fn(F.pad(x, (0, -w % multiple, 0, -h % multiple), 'reflect'))[..., :h, :w]


# ----------------------------------------------------------------------------- lightweight / unsupervised
def zero_dce_pp(code_root, dataset):
    """Zero-DCE++ (one unsupervised weight). The official script crops to a multiple of 12;
    we reflect-pad instead so that the output keeps the native size."""
    cpu_patches()
    repo = os.path.join(code_root, 'Zero-DCE_extension', 'Zero-DCE++')
    model = repo_import(repo, 'model').enhance_net_nopool(12)
    model.load_state_dict(torch.load(os.path.join(repo, 'snapshots_Zero_DCE++', 'Epoch99.pth')))
    model.eval()
    return {'official': lambda x: pad_to(x, 12, lambda z: model(z)[0])}


def sci(code_root, dataset):
    """SCI, 'medium' weight (trained mainly on LOL and LSRW according to the README)."""
    cpu_patches()
    repo = os.path.join(code_root, 'SCI', 'CVPR')
    model = repo_import(repo, 'model').Finetunemodel(os.path.join(repo, 'weights', 'medium.pt')).eval()
    return {'official': lambda x: model(x)[1]}


def ruas(code_root, dataset):
    """RUAS, 'lol' weight; the official script saves the last enhancement output for it."""
    cpu_patches()
    repo = os.path.join(code_root, 'RUAS')
    cwd = os.getcwd()
    os.chdir(repo)   # the network loads model/denoise.pt by a relative path
    try:
        model = repo_import(repo, 'model').Network()
        model.load_state_dict(torch.load(os.path.join(repo, 'ckpt', 'lol.pt')))
    finally:
        os.chdir(cwd)
    model.eval()
    return {'official': lambda x: model(x)[0][-1]}


def iat(code_root, dataset):
    """IAT: LOLv1 weight without input normalisation, LOLv2-Real weight with (0.5, 0.5) normalisation."""
    cpu_patches()
    repo = os.path.join(code_root, 'Illumination-Adaptive-Transformer', 'IAT_enhance')
    sys.modules.setdefault('imp', type(sys)('imp'))   # unused `import imp` (module removed in Python 3.12)
    model = repo_import(repo, 'model.IAT_main').IAT()
    weights, norm = {'lolv1': ('best_Epoch_lol_v1.pth', False), 'lolv2_real': ('best_Epoch_lol.pth', True)}[dataset]
    model.load_state_dict(_state(WEIGHT_OVERRIDES.get('iat') or os.path.join(repo, weights)))
    model.eval()
    return {'official': lambda x: model((x - 0.5) / 0.5 if norm else x)[2]}


def mobileie(code_root, dataset):
    """MobileIE, re-parameterised (slim) model, as in the README's test instructions."""
    cpu_patches()
    repo = os.path.join(code_root, 'MobileIE')
    mod = repo_import(repo, 'model')
    model = mod.MobileIELLENetS(channels=12)
    weights = {'lolv1': 'lolv1_best_slim.pkl', 'lolv2_real': 'lolv2_real_best_slim.pkl'}[dataset]
    state = torch.load(WEIGHT_OVERRIDES.get('mobileie') or os.path.join(repo, 'pretrain', weights), map_location='cpu')
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # a training checkpoint (original network, as saved by MobileIE's main.py): re-parameterise it exactly
        full = mod.MobileIELLENet(channels=12, rep_scale=4)
        full.load_state_dict(state)
        model = full.slim()
    model.eval()
    return {'official': model}


def multinex(code_root, dataset):
    """Multinex (CVPR 2026), full model; reflect-pad to a multiple of 2, GT-mean off (its default)."""
    import importlib.util
    import yaml
    cpu_patches()
    repo = os.path.join(code_root, 'Multinex')
    spec = importlib.util.spec_from_file_location(
        'multinex_arch', os.path.join(repo, 'basicsr', 'models', 'archs', 'Multinex_arch.py'))
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)
    tag = {'lolv1': 'LOL-v1', 'lolv2_real': 'LOL-v2-real'}[dataset]
    with open(os.path.join(repo, 'Options', f'Multinex_{tag}.yaml')) as f:
        kwargs = yaml.safe_load(f)['network_g']
    model = getattr(arch, kwargs.pop('type'))(**kwargs)
    model.load_state_dict(_state(WEIGHT_OVERRIDES.get('multinex') or os.path.join(repo, 'pretrained_weights', f'Multinex_{tag}.pth'), 'params'))
    model.eval()
    return {'official': lambda x: pad_to(x, 2, model)}


# ----------------------------------------------------------------------------- larger supervised models
def weights_dir(code_root, *parts):
    return os.path.join(code_root, 'weights', *parts)


def snr_aware(code_root, dataset):
    """SNR-Aware (CVPR 2022). As in the official test: the SNR map comes from a 5x5 box blur
    of the input; other sizes are reflect-padded to a multiple of 4 (LOL needs none)."""
    import cv2
    cpu_patches()
    repo = os.path.join(code_root, 'SNR-Aware-Low-Light-Enhance')
    arch = repo_import(repo, 'models.archs.low_light_transformer')
    model = arch.low_light_transformer(nf=64, nframes=5, groups=8, front_RBs=1, back_RBs=1, center=None,
                                       predeblur=True, HR_in=True, w_TSA=True)
    weights = {'lolv1': 'LOLv1.pth', 'lolv2_real': 'LOLv2_real.pth'}[dataset]
    state = torch.load(weights_dir(code_root, 'snr', 'pretrain_model', weights))
    model.load_state_dict({k.replace('module.', '', 1): v for k, v in state.items()})
    model.eval()

    def luma(t):
        return t[:, 0:1] * 0.299 + t[:, 1:2] * 0.587 + t[:, 2:3] * 0.114

    def run(x):
        nf = cv2.blur(x[0].permute(1, 2, 0).numpy() * 255.0, (5, 5)) / 255.0
        nf = torch.from_numpy(nf).float().permute(2, 0, 1)[None]
        light = luma(nf)
        mask = light / (torch.abs(luma(x) - light) + 0.0001)
        mask = (mask / (mask.flatten(1).max(1)[0].view(-1, 1, 1, 1) + 0.0001)).clamp(0, 1)
        return pad_to(torch.cat([x, mask], 1), 4, lambda z: model(z[:, :3], z[:, 3:]))
    return {'official': run}


def llflow(code_root, dataset):
    """LLFlow (AAAI 2022), standard model. Input: log of the padded image concatenated with its
    per-channel histogram equalisation (confs/LOL-pc.yml, LOLv2-pc.yml). The official test script
    rescales the output to the ground-truth mean (GT-mean); we save the output without it, since our
    scorer reports both protocols. The LOLv2 weight was trained on LOLv2-Real and -Synthetic."""
    import cv2
    cpu_patches()
    repo = os.path.join(code_root, 'LLFlow', 'code')
    for name in list(sys.modules):
        if name.split('.')[0] in _CLASHING + ('options', 'data'):
            del sys.modules[name]
    sys.path.insert(0, repo)
    try:
        from options import options as option
        from models import create_model
        conf = {'lolv1': 'LOL-pc.yml', 'lolv2_real': 'LOLv2-pc.yml'}[dataset]
        opt = option.parse(os.path.join(repo, 'confs', conf), is_train=False)
        opt['gpu_ids'] = None
        opt = option.dict_to_nonedict(opt)
        model = create_model(opt)
    finally:
        sys.path.remove(repo)
    weights = {'lolv1': 'llflow_LOL.pth', 'lolv2_real': 'llflow_LOLv2.pth'}[dataset]
    model.load_network(load_path=weights_dir(code_root, weights), network=model.netG)
    model.netG.eval()

    def net(x):
        img = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        his = np.stack([cv2.equalizeHist(np.ascontiguousarray(img[..., c])) for c in range(3)], -1)
        his = torch.from_numpy(his.astype(np.float32) / 255).permute(2, 0, 1)[None]
        lq = torch.cat([torch.log(torch.clamp(x + 1e-3, min=1e-3)), his], 1)
        return model.get_sr(lq=lq, heat=None)
    def run(x):
        h, w = x.shape[-2:]
        if h % 8 == 0 and w % 8 == 0:   # LOL/LSRW sizes: as in test.py (pad to a multiple of 2)
            return pad_to(x, 2, net)
        # other sizes: as in test_unpaired.py, centred cv2.BORDER_REFLECT padding by 16 - (size % 16)
        ph, pw = 16 - h % 16, 16 - w % 16
        t, l = ph // 2, pw // 2
        z = torch.from_numpy(np.pad(x[0].numpy(), ((0, 0), (t, ph - t), (l, pw - l)), 'symmetric'))[None]
        return net(z)[..., t:t + h, l:l + w]
    return {'official': run}


def gsad(code_root, dataset):
    """GSAD (NeurIPS 2023), conditional diffusion with the official val schedules (20 steps LOLv1,
    10 steps LOLv2-Real). As in the official test, the input is symmetrically padded (8 px top/bottom
    and 4 px left/right on LOL, i.e. to the next multiple of 16 above the size) and the output cropped
    back. The official test applies GT-mean before saving; we do not (our scorer reports both).
    The sampler is stochastic, so the RNG is seeded with the config seed before every image."""
    import json
    cpu_patches()
    repo = os.path.join(code_root, 'GSAD')
    tag = {'lolv1': 'lolv1', 'lolv2_real': 'lolv2_real'}[dataset]
    with open(os.path.join(repo, 'config', f'{tag}_test.json')) as f:
        opt = json.load(f)
    opt.update(phase='test', uncertainty_train=False, gpu_ids=None, distributed=False)
    networks = repo_import(repo, 'model.networks')
    for name in list(sys.modules):   # the diffusion modules are imported lazily inside define_G
        if name.split('.')[0] in _CLASHING:
            del sys.modules[name]
    sys.path.insert(0, repo)
    try:
        net = networks.define_G(opt)
    finally:
        sys.path.remove(repo)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['train'], torch.device('cpu'))  # as in DDPM.__init__
    state = torch.load(weights_dir(code_root, 'gsad', f'{tag}_gen.pth'), map_location='cpu')
    net.load_state_dict({k.replace('module.', '', 1): v for k, v in state.items()})
    net.to(DEVICE)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], torch.device(DEVICE))
    net.eval()

    def run(x):
        h, w = x.shape[-2:]
        ph, pw = -(-(h + 1) // 16) * 16 - h, -(-(w + 1) // 16) * 16 - w
        t, l = ph // 2, pw // 2
        # numpy 'symmetric' == cv2.BORDER_REFLECT used by the official loader
        z = torch.from_numpy(np.pad(x[0].numpy(), ((0, 0), (t, ph - t), (l, pw - l)), 'symmetric'))[None].to(DEVICE)
        torch.manual_seed(opt['seed'])
        y = net.super_resolution(z * 2 - 1, False)
        y = (y.clamp(-1, 1) + 1) / 2
        return y.view(1, 3, *z.shape[-2:])[..., t:t + h, l:l + w].float().cpu()
    return {'official': run}


def glare(code_root, dataset):
    """GLARE (ECCV 2024). As in infer_dataset_*.py: log input, reflect-pad 20 px at the bottom and the
    left (plus up to 3 px more at the bottom so other sizes stay a multiple of 4), crop back. GT-mean
    is not applied (the official script applies it). The CUDA-only modulated deformable convolution is
    replaced by torchvision.ops.deform_conv2d, the fallback BasicSR itself uses (same offset layout)."""
    import torchvision
    cpu_patches()
    repo = os.path.join(code_root, 'GLARE', 'code')
    if 'pytorch_lightning' not in sys.modules:   # only used as the base class of the VQ model
        pl = type(sys)('pytorch_lightning')
        pl.LightningModule = torch.nn.Module
        sys.modules['pytorch_lightning'] = pl
    for name in list(sys.modules):
        if name.split('.')[0] in _CLASHING + ('options', 'data'):
            del sys.modules[name]
    sys.path.insert(0, repo)
    try:
        from options import options as option
        from models import create_model
        import models.modules.losses as glare_losses   # training-only VGG loss, built on CUDA in __init__
        glare_losses.PerceptualNetwork = torch.nn.Module
        conf, sub = {'lolv1': ('LOL.yml', 'glare_lol'), 'lolv2_real': ('LOL-v2-real.yml', 'glare_lolv2')}[dataset]
        opt = option.parse(os.path.join(repo, 'confs', conf), is_train=False)
        opt['gpu_ids'] = None
        opt['path']['pretrained_vqgan'] = weights_dir(code_root, sub, 'vqgan.pkl')
        opt['path']['pretrain_model_G'] = opt['model_path'] = weights_dir(code_root, sub, 'net_G.pth')
        opt = option.dict_to_nonedict(opt)
        model = create_model(opt)
        decoder = sys.modules['models.modules.deformableDecoder_arch']
    finally:
        sys.path.remove(repo)

    def modulated_deform_conv(x, offset, mask, weight, bias, stride, padding, dilation, groups, deformable_groups):
        return torchvision.ops.deform_conv2d(x, offset, weight, bias, stride=stride, padding=padding,
                                             dilation=dilation, mask=mask)
    decoder.modulated_deform_conv = modulated_deform_conv
    model.load_network(load_path=weights_dir(code_root, sub, 'net_G.pth'), network=model.netG)
    model.netG.to(DEVICE).eval()
    model.net_hq.to(DEVICE)

    def run(x):
        h, w = x.shape[-2:]
        bottom, left = 20 + (-(h + 20) % 4), 20 + (-(w + 20) % 4)
        lq = torch.from_numpy(np.pad(x[0].numpy(), ((0, 0), (0, bottom), (left, 0)), 'reflect'))[None].to(DEVICE)
        lq = torch.log(torch.clamp(lq + 1e-3, min=1e-3))
        # the official inference runs under CUDA mixed precision
        with torch.autocast('cuda', enabled=DEVICE.startswith('cuda')):
            y = model.get_sr(lq=lq, heat=None)
        return y[:, :, :h, left:].float().cpu()
    return {'official': run}


METHODS = {'retinexformer': retinexformer, 'hvi_cidnet': hvi_cidnet, 'snr_aware': snr_aware, 'llflow': llflow,
           'glare': glare,
           'gsad': gsad,
           'zero_dce_pp': zero_dce_pp, 'sci': sci, 'ruas': ruas, 'iat': iat, 'mobileie': mobileie,
           'multinex': multinex}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--code_root', required=True)
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--output', default='baseline_outputs')
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--datasets', nargs='+', default=list(TEST_SETS))
    parser.add_argument('--weights', nargs='*', default=[], metavar='METHOD=PATH',
                        help='use retrained weights instead of the released ones')
    parser.add_argument('--device', default='cpu', help="device for GLARE and GSAD (e.g. 'cuda')")
    args = parser.parse_args()
    global DEVICE
    DEVICE = args.device
    WEIGHT_OVERRIDES.update(dict(w.split('=', 1) for w in args.weights))
    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count())

    for method in args.methods:
        for dataset in args.datasets:
            variants = METHODS[method](args.code_root, WEIGHTS_FOR[dataset])
            low_dir = os.path.join(args.data_root, TEST_SETS[dataset])
            files = sorted(f for f in os.listdir(low_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
            for tag, fn in variants.items():
                name = method if tag == 'official' else f'{method}_{tag}'
                out_dir = os.path.join(args.output, name, dataset)
                os.makedirs(out_dir, exist_ok=True)
                for f in files:
                    out_path = os.path.join(out_dir, os.path.splitext(f)[0] + '.png')
                    if not os.path.exists(out_path):
                        save_image(fn(load_image(os.path.join(low_dir, f))), out_path)
                print(f'{name} {dataset}: {len(files)} images -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
