# Third-party code

- `voice1/third_party/matcha/`: from [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) (MIT, see its LICENSE):
  `text_encoder.py`, `flow_matching.py`, `decoder.py`, `transformer.py` and `utils/model.py` (as `model_utils.py`).
  Changes: imports made package-relative; logging via the standard library; the `conformer` import made optional.
- `voice1/third_party/cosyvoice/`: from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0, see its LICENSE):
  the HiFT generator and F0 predictor with their small dependencies. Changes: imports made package-relative.
- Watermarking uses [AudioSeal](https://github.com/facebookresearch/audioseal) (MIT), installed as a dependency.
- G2P uses [misaki](https://github.com/hexgrad/misaki) (Apache-2.0), installed as a dependency.
