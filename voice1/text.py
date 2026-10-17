"""Text front end: misaki US-English G2P, the model's symbol vocabulary, style tags and pronunciation overrides.

Vocabulary (163 ids): 0 = blank, 1..114 phoneme and punctuation symbols, 115..146 style-tag slots, 147..162 reserved.
Style tags: "[happy] Hello!". Pronunciation overrides: "[Maya](/ˈmaɪə/)" (standard IPA or misaki symbols).
"""
import re
from functools import lru_cache

PAD = "_"
PHONEME_SYMBOLS = (
    ";:,.!?—…\"()“” ̃ʣʥʦʨᵝꭧAIOQSTWYᵊabcdefhijklmnopqrstuvwxyz"
    "ɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨ"
    "ɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃ"
    "ʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗"
    "↘ᵻ"
)
NUM_TAGS = 32
NUM_SPARE = 16
assert len(PHONEME_SYMBOLS) == 114 and len(set(PHONEME_SYMBOLS)) == 114

SYMBOLS = [PAD] + list(PHONEME_SYMBOLS) + [f"<tag_{i}>" for i in range(NUM_TAGS)] + [f"<res_{i}>" for i in range(NUM_SPARE)]
N_VOCAB = len(SYMBOLS)  # 163
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
TAG_BASE = 1 + len(PHONEME_SYMBOLS)
SPACE_ID = SYM2ID[" "]

TAG_RE = re.compile(r"\[([a-z][a-z ]*)\](?!\()")   # [laughs]; not a pronunciation override [word](/phonemes/)
OVERRIDE_RE = re.compile(r"\[([^\]]+)\]\(/([^/]+)/\)")
# Standard IPA -> misaki US symbols (what the model was trained on): diphthongs are single letters, affricates are ligatures.
MISAKI_VOWELS = "AIOWYQaeiouæɑɐɒɔəɛɜɨɪʊʌᵊᵻ"
IPA_TO_MISAKI = [("aɪ", "I"), ("eɪ", "A"), ("aʊ", "W"), ("oʊ", "O"), ("əʊ", "O"), ("ɔɪ", "Y"), ("dʒ", "ʤ"), ("tʃ", "ʧ"),
                 ("ɝ", "ɜɹ"), ("ɚ", "əɹ"), ("r", "ɹ"), ("g", "ɡ"), ("ɫ", "l"), ("ː", ""), ("'", "ˈ")]


def ipa_to_misaki(ph):
    """Map a pronunciation written in standard IPA to misaki's symbols; misaki input passes through unchanged."""
    for a, b in IPA_TO_MISAKI:
        ph = ph.replace(a, b)
    ph = re.sub(r"([ˈˌ])([^ˈˌ" + MISAKI_VOWELS + r"]+)", r"\2\1", ph)  # IPA marks stress before the syllable, misaki before the vowel
    bad = sorted({c for c in ph if c not in SYM2ID or c == PAD})
    if bad:
        raise ValueError(f"pronunciation /{ph}/ has symbols outside the vocab: {bad}")
    return ph


def normalise_overrides(text):
    """'[Maya](/ˈmaɪə/)' -> '[Maya](/ˈmIə/)' so misaki's override syntax gets in-vocab symbols."""
    return OVERRIDE_RE.sub(lambda m: f"[{m.group(1)}](/{ipa_to_misaki(m.group(2))}/)", text)


@lru_cache(maxsize=1)
def _g2p():
    from misaki import en, espeak
    return en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False), unk="")


def phonemize(text):
    """Phonemize plain text (no tags) with misaki US English."""
    ps, _ = _g2p()(text)
    return ps.strip()


def text_to_phoneme_seq(text, tag_map):
    """'Oh, [gasp] it is you!' -> ['ˈO,', '<tag_2>', 'ɪt ɪz ju!'] style segments joined with spaces.

    Returns the phoneme string with tags rendered as <tag_k> placeholders.
    """
    text = normalise_overrides(text)
    out, pos = [], 0
    for m in TAG_RE.finditer(text):
        seg = text[pos : m.start()].strip()
        if seg:
            out.append(phonemize(seg))
        name = m.group(1)
        if name not in tag_map:
            raise KeyError(f"unknown tag [{name}]; supported: {sorted(tag_map)}")
        out.append(f"<tag_{tag_map[name]}>")
        pos = m.end()
    seg = text[pos:].strip()
    if seg:
        out.append(phonemize(seg))
    return " ".join(p for p in out if p)


def phoneme_seq_to_ids(ps):
    ids = []
    for part in re.split(r"(<tag_\d+>)", ps):
        if part.startswith("<tag_"):
            ids.append(SYM2ID[part])
        else:
            for ch in part:
                if ch not in SYM2ID or ch == PAD:
                    raise ValueError(f"symbol {ch!r} not in vocab (from {ps!r})")
                ids.append(SYM2ID[ch])
    return ids


def intersperse(ids, blank=0):
    out = [blank] * (len(ids) * 2 + 1)
    out[1::2] = ids
    return out


def encode(text, tag_map, add_blank=True):
    ps = text_to_phoneme_seq(text, tag_map)
    ids = phoneme_seq_to_ids(ps)
    return (intersperse(ids) if add_blank else ids), ps
