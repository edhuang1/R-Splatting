import torch
import torch.nn as nn
import torch.nn.functional as F

def sn(conv):
    return nn.utils.spectral_norm(conv)

class Disc2D(nn.Module):
    """
    PatchGAN-style discriminator on feature maps (N, C, H, W).
    in_ch: feature channel of latent / ran_latent
    ndf: base channels of D
    """
    def __init__(self, in_ch: int, ndf: int = 64, num_layers: int = 3):
        super().__init__()
        layers = [sn(nn.Conv2d(in_ch, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True)]
        ch = ndf
        for _ in range(1, num_layers):
            layers += [sn(nn.Conv2d(ch, ch*2, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True)]
            ch *= 2
        # Final 1x1 logits head (no sigmoid; use BCEWithLogits or hinge)
        layers += [sn(nn.Conv2d(ch, 1, 3, 1, 1))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # logits, shape ~ (N, 1, H', W')


class GANLoss(nn.Module):
    """
    'hinge' / 'bce' / 'mse'(LSGAN) for feature-space GAN.
    用法：
      d_loss = crit.d_loss(D(real_latent), D(fake_latent))
      g_loss = crit.g_loss(D(fake_latent))
    """
    def __init__(self, mode='hinge'):
        super().__init__()
        mode = mode.lower()
        assert mode in ['hinge', 'bce', 'mse']
        self.mode = mode
        if mode == 'bce':
            self.crit = nn.BCEWithLogitsLoss()
        elif mode == 'mse':
            self.crit = nn.MSELoss()
        else:
            self.crit = None  # hinge 手写

    @staticmethod
    def _ones_like(x):  return torch.ones_like(x)
    @staticmethod
    def _zeros_like(x): return torch.zeros_like(x)

    def d_loss(self, d_real, d_fake):
        if self.mode == 'hinge':
            loss_real = F.relu(1 - d_real).mean()
            loss_fake = F.relu(1 + d_fake).mean()
            return loss_real + loss_fake
        elif self.mode == 'bce':
            t_real = self._ones_like(d_real)
            t_fake = self._zeros_like(d_fake)
            return self.crit(d_real, t_real) + self.crit(d_fake, t_fake)
        else:  # 'mse'
            t_real = self._ones_like(d_real)
            t_fake = self._zeros_like(d_fake)
            return self.crit(d_real, t_real) + self.crit(d_fake, t_fake)

    def g_loss(self, d_fake):
        if self.mode == 'hinge':
            return -d_fake.mean()
        elif self.mode == 'bce':
            return self.crit(d_fake, self._ones_like(d_fake))
        else:  # 'mse'
            return self.crit(d_fake, self._ones_like(d_fake))
