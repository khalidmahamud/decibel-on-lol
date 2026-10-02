"""Retinexformer with the global stage of DDA-LFNet as a front-end (copied into basicsr/models/archs/).

The front-end pre-enhances the input (predicted target distribution -> histogram specification, chroma transform,
gain transfer); Retinexformer, unchanged, restores the pre-enhanced image. Requires the DDA-LFNet code on PYTHONPATH.
"""
import torch.nn as nn

from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
from ddalfnet.models.plugin import GlobalFrontEnd


class RetinexFormerDDA(nn.Module):
    def __init__(self, num_bins=64, predictor_width=32, predictor_size=128, **retinexformer_kwargs):
        super().__init__()
        self.front = GlobalFrontEnd(num_bins=num_bins, predictor_width=predictor_width, predictor_size=predictor_size)
        self.backbone = RetinexFormer(**retinexformer_kwargs)
        self.last = None            # front-end outputs of the last forward pass, for the distribution loss

    def forward(self, x, teacher=None):
        self.last = self.front(x, teacher)
        return self.backbone(self.last['pre'])
