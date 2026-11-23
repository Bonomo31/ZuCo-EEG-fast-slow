"""RatioWaveNet + fixed RDWT for the ZuCo whole-reading benchmark.

RDWT matches Bonomo31/RatioWaveNet BCI2a_IV/preprocessRDWT.py:
db4, rational filter resampling, hard detail threshold, no downsampling.
Applied AFTER training-only standardization by the existing ZuCo engine.
The architecture is the declared 250-sample/3-head PyTorch adaptation.
Training uses the common benchmark optimizer, without original L2/max-norm.
Upstream model blocks carry Apache-2.0 attribution to Hamdi Altaheri (2022).
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RDWT_OPTIONS = dict(wavelet='db4', levels=4, dilation_factors=[3/2,5/3,7/4,9/5],
                    threshold=5.5, order='after_training_only_channel_scaler',
                    scope='each_physical_250_sample_window', trainable=False,
                    precision='float64 convolution and threshold; cast each stage to input dtype')


class FixedRDWT(nn.Module):
    """Exact operations of the archived NumPy RDWT, vectorized for GPU batches."""
    def __init__(self):
        super().__init__()
        try:
            import pywt
        except ImportError as exc:
            raise ImportError('RDWT requires PyWavelets: python -m pip install PyWavelets') from exc
        from scipy.signal import resample
        wavelet=pywt.Wavelet(RDWT_OPTIONS['wavelet'])
        self.lengths=[]
        for i, factor in enumerate(RDWT_OPTIONS['dilation_factors']):
            length=max(1,int(len(wavelet.dec_lo)*factor))
            self.lengths.append(length)
            for kind, coefficients in [('lo',wavelet.dec_lo),('hi',wavelet.dec_hi)]:
                kernel=resample(np.asarray(coefficients),length)
                # torch convolutions correlate, whereas np.convolve flips the filter.
                self.register_buffer(f'{kind}_{i}',torch.tensor(kernel.copy(),dtype=torch.float64).flip(0).reshape(1,1,-1))

    @staticmethod
    def convolve(x, kernel):
        length=kernel.shape[-1]
        # This asymmetry for even kernels matches np.convolve(mode='same').
        # Original np.convolve promotes float32 inputs with float64 SciPy filters.
        return F.conv1d(F.pad(x.to(torch.float64),(length//2,(length-1)//2)),kernel.to(torch.float64))

    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=250 or not x.is_floating_point():
            raise ValueError('RDWT requires floating B x channels x 250 windows.')
        shape=x.shape; approx=x.reshape(-1,1,250); details=[]
        for i in range(4):
            detail=self.convolve(approx,getattr(self,f'hi_{i}'))
            detail=torch.where(detail.abs()<RDWT_OPTIONS['threshold'],torch.zeros_like(detail),detail).to(x.dtype)
            approx=self.convolve(approx,getattr(self,f'lo_{i}')).to(x.dtype)
            details.append(detail)
        reconstructed=approx
        for detail in reversed(details): reconstructed=reconstructed+detail
        return reconstructed.reshape(shape)


class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, (self.dilation[0]*(self.kernel_size[0]-1), 0)))


class Attention(nn.Module):
    """Keras MHA: 2 heads * key_dim8, projecting back to 32 features."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32, eps=1e-6)
        self.q = nn.Linear(32, 16); self.k = nn.Linear(32, 16)
        self.v = nn.Linear(32, 16); self.out = nn.Linear(16, 32)
        self.drop_scores = nn.Dropout(.5); self.drop_out = nn.Dropout(.3)

    def forward(self, x):
        z = self.norm(x); b, t, _ = z.shape
        q, k, v = [layer(z).reshape(b, t, 2, 8).transpose(1, 2)
                   for layer in [self.q, self.k, self.v]]
        weights = self.drop_scores((q @ k.transpose(-2, -1) / math.sqrt(8)).softmax(-1))
        z = (weights @ v).transpose(1, 2).reshape(b, t, 16)
        return x + self.drop_out(self.out(z))


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            CausalConv(32, 32, 4, dilation=dilation), nn.BatchNorm1d(32, eps=.001, momentum=.01),
            nn.ELU(), nn.Dropout(.3),
            CausalConv(32, 32, 4, dilation=dilation), nn.BatchNorm1d(32, eps=.001, momentum=.01),
            nn.ELU(), nn.Dropout(.3))

    def forward(self, x):
        return F.elu(x + self.layers(x))


class RatioWaveNetBackbone(nn.Module):
    def __init__(self, channels=105, samples=250):
        super().__init__()
        if (channels, samples) != (105, 250):
            raise ValueError('Adaptation fixed before testing: 105 channels x 250 samples.')
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, (1, 64), padding='same', bias=False),
            nn.BatchNorm2d(16, eps=.001, momentum=.01),
            nn.Conv2d(16, 32, (channels, 1), groups=16, bias=False),
            nn.BatchNorm2d(32, eps=.001, momentum=.01), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(.5),
            nn.Conv2d(32, 32, (1, 16), padding='same', bias=False),
            nn.BatchNorm2d(32, eps=.001, momentum=.01), nn.ELU(),
            nn.AvgPool2d((1, 7)), nn.Dropout(.5))
        self.attention = nn.ModuleList([Attention() for _ in range(3)])
        self.tcn = nn.ModuleList([nn.Sequential(TemporalBlock(1), TemporalBlock(2)) for _ in range(3)])
        self.classifiers = nn.ModuleList([nn.Linear(32, 2) for _ in range(3)])
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                if isinstance(m, CausalConv): nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                else: nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (105, 250):
            raise ValueError('Expected B x 105 x 250 physical EEG samples.')
        z = self.cnn(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
        logits = []
        for i in range(3):
            block = self.attention[i](z[:, i:z.shape[1]-3+i+1, :])
            block = self.tcn[i](block.transpose(1, 2))[:, :, -1]
            logits.append(self.classifiers[i](block))
        return torch.stack(logits).mean(0), None


class RatioWaveNetRDWT(nn.Module):
    def __init__(self,channels=105,samples=250):
        super().__init__()
        self.rdwt=FixedRDWT()
        self.backbone=RatioWaveNetBackbone(channels,samples)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(105,250):
            raise ValueError('Expected B x 105 x 250 physical EEG samples.')
        return self.backbone(self.rdwt(x))
