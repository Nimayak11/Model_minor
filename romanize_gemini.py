from google import genai
from google.genai import types
import os

API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_KEY_HERE")
client = genai.Client(api_key=API_KEY)

SYSTEM_PROMPT = (
    "You are a transliteration engine.\n"
    "Convert Hindi text written in Devanagari into natural Roman Hindi (Hinglish).\n"
    "- Preserve meaning and word order.\n"
    "- Keep existing English words exactly as they are.\n"
    "- Do NOT translate to English.\n"
    "- Only change Hindi words from Devanagari to how people normally type in chats.\n"
    "- Do not add or remove words.\n"
    "Return only the converted sentence."
)

def devanagari_to_hinglish(text: str) -> str:
    # New: pass a single string (or list of strings), not role/parts dicts
    response = client.models.generate_content(
        model="gemini-2.5-flash",  # or any available Gemini model [web:96][web:130]
        contents=f"{SYSTEM_PROMPT}\n\nTEXT:\n{text}",
        config=types.GenerateContentConfig(temperature=0.1),
    )
    return response.text.strip()
