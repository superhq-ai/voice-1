"""voice-1: fast, expressive text-to-speech (24 kHz), inference only.

    from voice1 import Voice1
    tts = Voice1.from_pretrained("superhq-ai/voice-1", device="mps")
    wav = tts("Hi! How was your day?")          # float32 mono numpy array at tts.sample_rate

Every output carries an inaudible AudioSeal watermark; check audio with voice1.detect_watermark(wav, sample_rate).
"""
import json
from pathlib import Path

import torch

from .model import BOUND_ID, SEP_ID, AcousticModel
from .normalize import normalize_for_tts
from .text import N_VOCAB, encode, intersperse
from .vocoder import build_vocoder, vocode
from .watermark import add_watermark, detect_watermark

__all__ = ["Voice1", "detect_watermark"]
__version__ = "0.1.0"
WEIGHTS, CONFIG = "voice-1.safetensors", "config.json"


class Voice1:
    def __init__(self, tensors, config, device="cpu"):
        from transformers import AlbertConfig, AlbertModel
        self.config, self.device = config, torch.device(device)
        self.sample_rate = config["sample_rate"]
        part = lambda p: {k[len(p) + 1:]: v for k, v in tensors.items() if k.startswith(p + ".")}   # noqa: E731
        context_encoder = AlbertModel(AlbertConfig(**config["text_encoder"]), add_pooling_layer=False)
        missing, unexpected = context_encoder.load_state_dict(part("text_encoder"), strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.model = AcousticModel(config["model"], N_VOCAB, context_encoder)
        sd = self.model.state_dict()
        self.model.load_state_dict({k: v.to(sd[k].dtype) for k, v in part("acoustic").items()})
        self.model.to(self.device).eval()
        self.vocoder = build_vocoder(part("vocoder"), str(self.device))
        self.voice = tensors["voice"].float()[None].to(self.device)
        self.kmap, self.tags, self.defaults = config["kmap"], config["tag_map"], config["inference"]

    @classmethod
    def from_pretrained(cls, repo_or_dir="superhq-ai/voice-1", device="cpu", revision=None):
        """repo_or_dir: a Hugging Face repo id or a local folder with voice-1.safetensors and config.json."""
        from safetensors.torch import load_file
        d = Path(repo_or_dir)
        if not (d / WEIGHTS).exists():
            from huggingface_hub import hf_hub_download
            d = Path(hf_hub_download(repo_or_dir, WEIGHTS, revision=revision)).parent
            hf_hub_download(repo_or_dir, CONFIG, revision=revision)
        return cls(load_file(str(d / WEIGHTS)), json.loads((d / CONFIG).read_text()), device)

    def _generate(self, text, prev_text, prev, **kw):
        ids, _ = encode(text, self.tags, add_blank=False)
        pids = encode(prev_text, self.tags, add_blank=False)[0] if prev_text else []
        lim = self.config["context"]
        cur = [self.kmap[t] for t in ids][:lim["max_positions"] - 3]
        room = max(0, lim["max_context"] - len(cur) - 3)
        old = [self.kmap[t] for t in pids if self.kmap[t] >= 0][-room:] if room else []
        c, off, n = [BOUND_ID] + old + [SEP_ID] + cur + [BOUND_ID], len(old) + 2, len(cur)
        dv = self.device
        x = torch.tensor([intersperse(ids)], device=dv)
        tp = torch.full_like(x, -1); tp[0, 1:2 * n:2] = torch.arange(off, off + n, device=dv)
        ctx = {"ids": torch.tensor([c], device=dv), "types": torch.tensor([[0] * off + [1] * (len(c) - off)], device=dv),
               "att": torch.ones(1, len(c), dtype=torch.long, device=dv), "tok_pos": tp}
        d = self.defaults
        settings = {"temperature": d["temperature"], "n_timesteps": d["steps"], **kw}
        return self.model.synthesise(x, torch.tensor([x.shape[1]], device=dv), self.voice, torch.tensor([d["style"]], device=dv),
                                     ctx, prev=prev, **settings)

    @torch.inference_mode()
    def __call__(self, text, prev_text=None, seed=None, watermark=True, **kw):
        """text: what to say. prev_text: the line said just before (shapes the delivery).
        kw: temperature (0.5), n_timesteps (16), length_scale (1.0; >1 is slower). watermark: keep it on, please."""
        if seed is not None:
            torch.manual_seed(seed)
        text, prev = normalize_for_tts(text), None
        if prev_text:
            prev_text = normalize_for_tts(prev_text)
            r0 = self._generate(prev_text, None, None, **kw)
            L = int(r0["mel_lengths"][0]); n = min(L, self.config["model"]["prev_max_frames"])
            prev = {"mel": r0["mel_norm"][:, :, L - n:L], "mask": torch.ones(1, 1, n, device=self.device)}
        r = self._generate(text, prev_text, prev, **kw)
        wav = vocode(self.vocoder, r["mel"][:, :, :int(r["mel_lengths"][0])]).squeeze(0).float().cpu().numpy()
        return add_watermark(wav, self.sample_rate) if watermark else wav
