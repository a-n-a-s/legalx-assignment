"""
Generate audio summaries from knowledge cards using gTTS.
Feature 5 – Audio Summary.

Usage: python generate_audio.py
       python generate_audio.py --act posco
"""

import json
import argparse
from pathlib import Path
from gtts import gTTS

KNOWLEDGE_DIR = Path("data/knowledge_cards")
AUDIO_DIR = Path("data/audio")


def generate_audio(act_name, text, lang="en"):
    tts = gTTS(text=text, lang=lang, slow=False)
    AUDIO_DIR.mkdir(exist_ok=True)
    out_path = AUDIO_DIR / f"{act_name}.mp3"
    tts.save(str(out_path))
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate audio summaries via gTTS")
    parser.add_argument("--act", "-a", help="Generate for a specific act only")
    args = parser.parse_args()

    if not KNOWLEDGE_DIR.exists():
        print(f"No knowledge_cards/ directory found. Run generate_knowledge_cards.py first.")
        return

    if args.act:
        card_paths = [KNOWLEDGE_DIR / f"{args.act}.json"]
    else:
        card_paths = sorted(KNOWLEDGE_DIR.glob("*.json"))

    generated = 0
    for card_path in card_paths:
        if not card_path.exists():
            print(f"  [!] {card_path.name} not found")
            continue

        card = json.loads(card_path.read_text(encoding="utf-8"))
        act_name = card_path.stem
        summary = card.get("summary", "")
        one_liner = card.get("one_liner", "")

        text_for_audio = f"{one_liner}. {summary}" if one_liner else summary
        if not text_for_audio.strip():
            print(f"  [!] No summary text in {card_path.name}")
            continue

        try:
            out = generate_audio(act_name, text_for_audio)
            print(f"  -> {out} ({len(text_for_audio)} chars)")
            generated += 1
        except Exception as e:
            print(f"  [ERROR] {act_name}: {e}")

    print(f"\nDone. {generated} audio file(s) in {AUDIO_DIR}/")


if __name__ == "__main__":
    main()
