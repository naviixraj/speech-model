import sys
from faster_whisper import WhisperModel

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

print("[1] Loading Whisper Base...")
model_base = WhisperModel("base", device="cpu", compute_type="int8")

# Let's inspect Whisper's supported languages and tokens
tamil_code = "ta"
print(f"Is 'ta' a valid language in Whisper: {tamil_code in model_base.supported_languages}")

# Test prompt tokenization
prompt = "Classroom teaching with code-switching between English, Hindi (हिंदी), and Tamil (தமிழ்). Students open your புத்தகம்."
print("Prompt length chars:", len(prompt))

print("\n[2] Loading Whisper Small to compare...")
try:
    model_small = WhisperModel("small", device="cpu", compute_type="int8")
    print("Small loaded successfully!")
except Exception as e:
    print("Failed to load small:", e)
