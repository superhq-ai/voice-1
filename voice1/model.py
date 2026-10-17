"""voice-1 acoustic model (inference only).

Text encoder with rotary attention and a flow-matching mel decoder (both from Matcha-TTS), a flow-matching duration sampler, and
conditioning on a speaker vector, a style slot and (optionally) the previous sentence's audio. A small ALBERT context encoder reads
the previous and current sentence; its features are added to the phoneme embeddings.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .third_party.matcha.flow_matching import CFM
from .third_party.matcha.model_utils import generate_path, sequence_mask
from .third_party.matcha.text_encoder import ConvReluNorm, Encoder

SEP_ID, BOUND_ID = 8, 0
LEN_MULT = 4   # the decoder halves time twice: mel lengths are padded to a multiple of 4


class _AttrDict(dict):
    __getattr__ = dict.__getitem__


class ChanNorm(nn.LayerNorm):
    """LayerNorm over channels at each frame of a (B, C, T) tensor."""

    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class FMDuration(nn.Module):
    """Duration sampler: flow matching on log-durations."""

    def __init__(self, in_ch, hidden=256, n_layers=4, kernel=3, p_dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(in_ch + 1, hidden, 1)
        self.t_emb = nn.Sequential(nn.Linear(64, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2) for _ in range(n_layers)])
        self.norms = nn.ModuleList([ChanNorm(hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(p_dropout)
        self.out = nn.Conv1d(hidden, 1, 1)

    @staticmethod
    def _sin(t, dim=64):
        half = dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * 1000 * f[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def estimate(self, xt, h, mask, t):
        z = self.inp(torch.cat([xt, h], 1)) + self.t_emb(self._sin(t))[..., None]
        for conv, norm in zip(self.layers, self.norms):
            z = z + self.drop(F.silu(norm(conv(z * mask))))
        return self.out(z) * mask

    @torch.no_grad()
    def sample(self, h, mask, steps=10, temperature=0.7):
        x = torch.randn(h.shape[0], 1, h.shape[2], device=h.device, dtype=h.dtype) * temperature
        for i in range(steps):
            t = torch.full((h.shape[0],), i / steps, device=h.device, dtype=h.dtype)
            x = x + self.estimate(x, h, mask, t) / steps
        return x * mask


class PrevStyleEncoder(nn.Module):
    """Previous sentence's mel -> a style vector (whole sentence + its last ~1 s) and trunk features."""

    def __init__(self, n_feats=80, hidden=256, out_dim=64, n_layers=6, kernel=5, tail_frames=50):
        super().__init__()
        self.tail = max(1, tail_frames // 4)
        self.inp = nn.Conv1d(n_feats, hidden, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2, stride=2 if i in (1, 3) else 1)
                                    for i in range(n_layers)])
        self.norms = nn.ModuleList([ChanNorm(hidden) for _ in range(n_layers)])
        self.att_all = nn.Conv1d(hidden, 1, 1)
        self.att_end = nn.Conv1d(hidden, 1, 1)
        self.out = nn.Linear(2 * hidden, out_dim)

    @staticmethod
    def _pool(h, att, m):
        w = att(h).masked_fill(m == 0, -1e4).softmax(-1)
        return (h * w).sum(-1)

    def forward(self, mel, mask):
        h, m = self.inp(mel) * mask, mask
        for conv, norm in zip(self.convs, self.norms):
            h2 = F.silu(norm(conv(h)))
            if conv.stride[0] == 2:
                m = F.max_pool1d(m, 2, ceil_mode=True)[..., :h2.shape[-1]]
                h = h2 * m
            else:
                h = (h + h2) * m
        L = m.sum(-1, keepdim=True)
        pos = torch.arange(m.shape[-1], device=m.device)[None, None]
        m_end = m * (pos >= (L - self.tail)).to(m.dtype)
        vec = self.out(torch.cat([self._pool(h, self.att_all, m), self._pool(h, self.att_end, m_end)], -1))
        return vec, h, m


class PrevTokenResampler(nn.Module):
    """K learned queries attend over the previous audio's features, giving K style tokens."""

    def __init__(self, d=256, k=8, n_layers=2, n_heads=4, ffn=1024):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(k, d))
        self.layers = nn.ModuleList([nn.ModuleDict({
            "ln_q": nn.LayerNorm(d), "ln_kv": nn.LayerNorm(d), "att": nn.MultiheadAttention(d, n_heads, batch_first=True),
            "ln_f": nn.LayerNorm(d), "ff": nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))}) for _ in range(n_layers)])

    def forward(self, h, m):
        kv = h.transpose(1, 2)
        pad = m.squeeze(1) == 0
        q = self.q.unsqueeze(0).expand(kv.shape[0], -1, -1)
        for L in self.layers:
            a, _ = L["att"](L["ln_q"](q), L["ln_kv"](kv), L["ln_kv"](kv), key_padding_mask=pad, need_weights=False)
            q = q + a
            q = q + L["ff"](L["ln_f"](q))
        return q


class TokenCrossAttention(nn.Module):
    """Phoneme states attend to the previous-audio style tokens."""

    def __init__(self, h, d_tok=256, n_heads=4):
        super().__init__()
        self.ln = nn.LayerNorm(h)
        self.att = nn.MultiheadAttention(h, n_heads, kdim=d_tok, vdim=d_tok, batch_first=True)

    def forward(self, x, tok, x_mask):
        a, _ = self.att(self.ln(x), tok, tok, need_weights=False)
        return x + a * x_mask.transpose(1, 2)


class AcousticModel(nn.Module):
    def __init__(self, cfg, n_vocab, context_encoder):
        super().__init__()
        e, d, c, ps, pt = cfg["encoder"], cfg["decoder"], cfg["cond"], cfg["prev_style"], cfg["prev_tokens"]
        self.n_feats = cfg["n_feats"]
        C = e["n_channels"]
        self.C, self.cond_dim = C, c["spk_dim"] + c["src_dim"] + c["prev_dim"]
        self.emb = nn.Embedding(n_vocab, C)
        self.bert = context_encoder
        self.ctx_proj = nn.Linear(768, C)
        self.prenet = ConvReluNorm(C, C, C, kernel_size=5, n_layers=3, p_dropout=0.5)
        self.spk_proj = nn.Linear(c["spk_in_dim"], c["spk_dim"])
        self.spk_null = nn.Parameter(torch.zeros(c["spk_dim"]))
        self.src_emb = nn.Embedding(c["n_sources"], c["src_dim"])
        self.q_emb = nn.Embedding(len(c["quality_edges"]) + 2, c["src_dim"])
        self.prev_enc = PrevStyleEncoder(self.n_feats, out_dim=c["prev_dim"], **ps)
        self.prev_null = nn.Parameter(torch.zeros(c["prev_dim"]))
        self.prev_tok = PrevTokenResampler(d=ps["hidden"], k=pt["k"], n_layers=pt["layers"], n_heads=pt["heads"])
        self.prev_tok_null = nn.Parameter(torch.zeros(pt["k"], ps["hidden"]))
        self.tok_to_style = nn.Linear(ps["hidden"], c["prev_dim"])
        H = C + self.cond_dim
        self.encoder = Encoder(H, e["filter_channels"], e["n_heads"], e["n_layers"], e["kernel_size"], e["p_dropout"])
        self.tok_xattn = nn.ModuleList([TokenCrossAttention(H, ps["hidden"], pt["heads"]) for _ in range(pt["xattn_blocks"])])
        self.proj_m = nn.Conv1d(H, self.n_feats, 1)
        self.dur = FMDuration(H, **cfg["duration"])
        self.decoder = CFM(in_channels=2 * self.n_feats, out_channel=self.n_feats,
                           cfm_params=_AttrDict(name="CFM", solver="euler", sigma_min=1e-4),
                           decoder_params=dict(d), n_spks=2, spk_emb_dim=self.cond_dim)
        self.register_buffer("mel_mean", torch.tensor(float(cfg["mel_mean"])))
        self.register_buffer("mel_std", torch.tensor(float(cfg["mel_std"])))

    def cond(self, spk_vec, style_id, prev=None):
        s = self.spk_proj(F.normalize(spk_vec, dim=-1))
        B = spk_vec.shape[0]
        if prev is None:
            p, tok = self.prev_null.expand(B, -1), self.prev_tok_null.unsqueeze(0).expand(B, -1, -1)
        else:
            vec, h, m = self.prev_enc(prev["mel"], prev["mask"])
            tok = self.prev_tok(h, m)
            p = vec + self.tok_to_style(tok.mean(1))
        q = torch.zeros_like(style_id)
        return torch.cat([s, self.src_emb(style_id) + self.q_emb(q), p.to(s.dtype)], -1), tok

    def context(self, ctx):
        h = self.bert(input_ids=ctx["ids"], token_type_ids=ctx["types"], attention_mask=ctx["att"]).last_hidden_state
        pos = ctx["tok_pos"].clamp(min=0)
        g = torch.gather(h, 1, pos[..., None].expand(-1, -1, h.shape[-1]))
        return g * (ctx["tok_pos"] >= 0)[..., None].to(g.dtype)

    def encode(self, x, x_lengths, cond, tok, ctx):
        h = self.emb(x) * math.sqrt(self.C)
        h = h + self.ctx_proj(self.context(ctx).to(h.dtype))
        h = h.transpose(1, 2)
        x_mask = sequence_mask(x_lengths, x.shape[1]).unsqueeze(1).to(h.dtype)
        h = self.prenet(h, x_mask)
        h = torch.cat([h, cond[..., None].expand(-1, -1, h.shape[-1])], 1)
        h = self.encoder(h, x_mask)
        hx = h.transpose(1, 2)
        for blk in self.tok_xattn:
            hx = blk(hx, tok.to(hx.dtype), x_mask)
        h = hx.transpose(1, 2)
        return h, self.proj_m(h) * x_mask, x_mask

    @torch.no_grad()
    def synthesise(self, x, x_lengths, spk_vec, style_id, ctx, prev=None, n_timesteps=16, temperature=0.5,
                   length_scale=1.0, dur_temperature=0.7, dur_steps=10):
        cond, tok = self.cond(spk_vec, style_id, prev)
        h, mu_x, x_mask = self.encode(x, x_lengths, cond, tok, ctx)
        logw = self.dur.sample(h.float(), x_mask.float(), dur_steps, dur_temperature)
        w = torch.clamp_min(torch.round(torch.exp(logw) * length_scale), 1) * x_mask
        y_lengths = torch.clamp_min(w.sum([1, 2]), 1).long()
        n = int(y_lengths.max())
        y_mask = sequence_mask(y_lengths, n + (-n) % LEN_MULT).unsqueeze(1).to(x_mask)
        attn = generate_path(w.squeeze(1), (x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)).squeeze(1))
        mu_y = torch.matmul(attn.transpose(1, 2).to(mu_x.dtype), mu_x.transpose(1, 2)).transpose(1, 2)
        est = self.decoder.estimator
        z = torch.randn_like(mu_y) * temperature
        for i in range(n_timesteps):
            t = torch.full((), i / n_timesteps, device=z.device, dtype=z.dtype)
            z = z + est(z, y_mask, mu_y, t, cond) / n_timesteps
        return {"mel": z * y_mask * self.mel_std + self.mel_mean, "mel_lengths": y_lengths, "mel_norm": z * y_mask}
