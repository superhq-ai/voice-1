"""HiFT vocoder (CosyVoice2, Apache-2.0): 80-bin log-mel at 50 frames/s -> 24 kHz waveform."""
import math

import torch

from .third_party.cosyvoice.hifigan.f0_predictor import ConvRNNF0Predictor
from .third_party.cosyvoice.hifigan.generator import HiFTGenerator

LOG_FLOOR = math.log(1e-5)


def build_vocoder(state_dict, device="cpu"):
    m = HiFTGenerator(in_channels=80, base_channels=512, nb_harmonics=8, sampling_rate=24000, nsf_alpha=0.1, nsf_sigma=0.003,
                      nsf_voiced_threshold=10, upsample_rates=[8, 5, 3], upsample_kernel_sizes=[16, 11, 7],
                      istft_params={"n_fft": 16, "hop_len": 4}, resblock_kernel_sizes=[3, 7, 11],
                      resblock_dilation_sizes=[[1, 3, 5]] * 3, source_resblock_kernel_sizes=[7, 7, 11],
                      source_resblock_dilation_sizes=[[1, 3, 5]] * 3, lrelu_slope=0.1, audio_limit=0.99,
                      f0_predictor=ConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512))
    m.load_state_dict({k: v.float() for k, v in state_dict.items()}, strict=True)
    return m.to(device).eval()


@torch.no_grad()
def vocode(vocoder, mel):
    """mel: (B, 80, frames) log-mel. Values below the log floor are clamped (they would otherwise turn into static)."""
    return vocoder.inference(mel.float().clamp(min=LOG_FLOOR))[0]
