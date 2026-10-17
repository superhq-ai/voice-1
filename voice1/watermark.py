"""Inaudible AudioSeal watermark (Meta, MIT) carrying a 16-bit voice-1 ID, and its detector."""
import numpy as np
import torch

WATERMARK_ID = 0x5631
_MODELS = {}


def _bits(n=WATERMARK_ID):
    return torch.tensor([[(n >> (15 - i)) & 1 for i in range(16)]])


def _model(kind):
    if kind not in _MODELS:
        from audioseal import AudioSeal
        _MODELS[kind] = (AudioSeal.load_generator("audioseal_wm_16bits") if kind == "gen" else
                         AudioSeal.load_detector("audioseal_detector_16bits")).eval()
    return _MODELS[kind]


@torch.inference_mode()
def add_watermark(wav, sample_rate):
    """The watermark is computed at 16 kHz (AudioSeal's rate), resampled to sample_rate and added."""
    import torchaudio.functional as AF
    x = torch.as_tensor(np.asarray(wav, dtype=np.float32))[None, None]
    w = _model("gen").get_watermark(AF.resample(x, sample_rate, 16000), sample_rate=16000, message=_bits())
    w = AF.resample(w, 16000, sample_rate)[..., : x.shape[-1]]
    w = torch.nn.functional.pad(w, (0, x.shape[-1] - w.shape[-1]))
    return (x + w).clamp(-1, 1)[0, 0].numpy()


@torch.inference_mode()
def detect_watermark(wav, sample_rate):
    """Returns (probability that the audio carries an AudioSeal watermark, whether its message is the voice-1 ID)."""
    import torchaudio.functional as AF
    x = torch.as_tensor(np.asarray(wav, dtype=np.float32))
    x = x.mean(-1) if x.ndim == 2 else x
    p, msg = _model("det").detect_watermark(AF.resample(x[None, None], sample_rate, 16000), sample_rate=16000)
    return float(p), bool((msg.int().cpu() == _bits()).all())
