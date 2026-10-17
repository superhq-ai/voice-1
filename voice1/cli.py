import argparse

import soundfile as sf

from . import Voice1


def main():
    ap = argparse.ArgumentParser(prog="voice1", description="Speak text with voice-1.")
    ap.add_argument("text")
    ap.add_argument("-o", "--out", default="out.wav")
    ap.add_argument("--prev", default=None, help="the line said just before (conversation context)")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--model", default="superhq-ai/voice-1", help="Hugging Face repo id or local folder")
    a = ap.parse_args()
    tts = Voice1.from_pretrained(a.model, device=a.device)
    sf.write(a.out, tts(a.text, prev_text=a.prev, seed=a.seed), tts.sample_rate)
    print(a.out)


if __name__ == "__main__":
    main()
