"""ImageCleanModel plus DDA-LFNet's distribution loss on the front-end's prediction (copied into basicsr/models/).

Identical to Retinexformer's training step except for the added term ``dist_weight * L_dist``
(option ``train: dist_weight``, default 1.0, as in DDA-LFNet).
"""
from collections import OrderedDict

import torch

from basicsr.models.image_restoration_model import ImageCleanModel, autocast


class ImageCleanDDAModel(ImageCleanModel):
    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        net = self.get_bare_model(self.net_g)
        with autocast(enabled=self.use_amp):
            preds = self.net_g(self.lq)
            if not isinstance(preds, list):
                preds = [preds]
            self.output = preds[-1]
            loss_dict = OrderedDict()
            l_pix = 0.
            for pred in preds:
                l_pix += self.cri_pix(pred, self.gt)
            loss_dict['l_pix'] = l_pix
            l_dist = net.front.distribution_loss(net.last, self.gt)
            loss_dict['l_dist'] = l_dist
            loss = l_pix + self.opt['train'].get('dist_weight', 1.0) * l_dist
        self.amp_scaler.scale(loss).backward()
        self.amp_scaler.unscale_(self.optimizer_g)
        if self.opt['train']['use_grad_clip']:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), 0.01)
        self.amp_scaler.step(self.optimizer_g)
        self.amp_scaler.update()
        self.log_dict = self.reduce_loss_dict(loss_dict)
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
