# voice-1

Inference code for **voice-1**, a fast, expressive text-to-speech model that runs locally, well faster than real time on a laptop
CPU or an Apple Silicon GPU. Weights and samples: [superhq-ai/voice-1](https://huggingface.co/superhq-ai/voice-1) on Hugging Face.

## Install

```bash
pip install git+https://github.com/superhq-ai/voice-1.git
```

## Use

```python
import soundfile as sf
from voice1 import Voice1

tts = Voice1.from_pretrained("superhq-ai/voice-1", device="cpu")   # or "mps" / "cuda"
wav = tts("Hi! I'm really glad you're here. How was your day?")
sf.write("hello.wav", wav, tts.sample_rate)

# Pass the line said just before as context:
wav = tts("I was home. Why? Did something happen?", prev_text="Where were you last night?")
```

From the command line:

```bash
voice1 "Umm, let me think about that for a second." -o out.wav --device mps
```

Options: `temperature` (default 0.5), `n_timesteps` (default 16), `length_scale` (>1 is slower), `seed`.
A style tag at the start of a line steers delivery, e.g. `[happy]`, `[gentle]`, `[curious]`, `[serious]`, `[warm]`.
Pronunciations can be given inline in IPA: `[Maya](/ˈmaɪə/)`.

## Watermarking

Every output carries an inaudible [AudioSeal](https://github.com/facebookresearch/audioseal) watermark identifying it as voice-1
speech. Check any audio with:

```python
from voice1 import detect_watermark
probability, is_voice1 = detect_watermark(wav, sample_rate)
```

Please keep it on: it helps people and platforms recognise AI-generated speech.

## Third-party code

See [NOTICE.md](NOTICE.md).

Please use this model lawfully and humanely: do not use it to impersonate real people, deceive, or harass.
