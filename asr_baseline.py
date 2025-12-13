# asr_baseline.py
import json
from pathlib import Path
from transformers import pipeline
from romanize_gemini import devanagari_to_hinglish

#from romanize import force_roman


def create_asr_pipeline(model_name: str = "openai/whisper-medium"):
    asr = pipeline(
        task="automatic-speech-recognition",
        model=model_name,
        device="cpu",
        generate_kwargs={"task": "transcribe","language": "hi",
        "no_repeat_ngram_size": 4,
        "length_penalty": 1.0,},  # transcription
        chunk_length_s=20,
    )
    return asr


def transcribe_file(asr, audio_path: str, output_dir: str = "outputs"):
    audio_path = Path(audio_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Transcribing: {audio_path}")
    result = asr(str(audio_path))
    text = result["text"]

    # 1) Gemini romanization
    roman_text = devanagari_to_hinglish(text)

    # Save Roman transcript
    gemini_path = output_dir / f"{audio_path.stem}_gemini_roman.txt"
    with gemini_path.open("w", encoding="utf-8") as f:
        f.write(roman_text + "\n")

    print("Original:", text)
    print("Roman   :", roman_text)

    # 2) Save original JSON + plain-text transcript
    json_path = output_dir / f"{audio_path.stem}_baseline.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    txt_path = output_dir / f"{audio_path.stem}_baseline.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(text + "\n")

    print(f"[INFO] Transcript:\n{text}")
    print(f"[INFO] Saved JSON to {json_path}")
    print(f"[INFO] Saved TXT  to {txt_path}")

    return text



def main():
    model_name = "openai/whisper-small"
    asr = create_asr_pipeline(model_name=model_name)
    audio_path = "data/audio/audio.wav"
    transcribe_file(asr, audio_path)


if __name__ == "__main__":
    main()
