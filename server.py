import os
import sys
import io
import re
import time
import wave
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import uvicorn
import base64
from faster_whisper import WhisperModel
import tts_engine

# Clean vocabulary prompts to provide spelling and dictionary hints without hallucinations
TA_EN_PROMPT = "வணக்கம், students, open your book, page 15, exam, questions, discuss, homework, எப்படி இருக்கீங்க, நல்லா இருக்கேன்."
HI_EN_PROMPT = "नमस्ते, students, book open karo, page 15, chapter, discuss, homework, ध्यान से सुनो."
TRI_PROMPT = "வணக்கம், नमस्ते, students, open your book, page 15, chapter, exam, discuss."
CODE_SWITCH_PROMPT = TRI_PROMPT

# Ensure UTF-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# CPU Threads optimization
cpu_threads = max(4, min(12, os.cpu_count() or 8))
print(f"[Whisper STT] Initializing faster-whisper (INT8) with {cpu_threads} CPU threads...")

# Preload models
MODELS = {}

def get_whisper_model(model_name: str = "base"):
    valid_names = {"tiny", "base", "small"}
    if model_name not in valid_names:
        model_name = "base"
    
    if model_name not in MODELS:
        # MEMORY OPTIMIZATION: Unload any previously loaded Whisper models to free RAM
        if len(MODELS) > 0:
            print("[Whisper STT] Freeing old models from memory to save RAM...")
            MODELS.clear()
            import gc
            gc.collect()

        print(f"[Whisper STT] Loading faster-whisper '{model_name}' (compute_type=int8)...")
        MODELS[model_name] = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads
        )
        print(f"[Whisper STT] Model '{model_name}' loaded successfully!")
    return MODELS[model_name]

# Preload 'base' for instant sub-second responses and 'small' for deep accuracy
print("[Whisper STT] Preloading default 'base' model for sub-second speed...")
get_whisper_model("base")

app = FastAPI(title="Ultra-Fast Teacher Speech-to-Text (Whisper)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def decode_wav_to_float32(wav_bytes: bytes):
    """
    Decodes raw WAV audio bytes into a 16kHz mono float32 numpy array.
    """
    try:
        with io.BytesIO(wav_bytes) as bio:
            with wave.open(bio, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                raw_frames = wf.readframes(n_frames)

                if sampwidth == 2:
                    audio = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    audio = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
                elif sampwidth == 1:
                    audio = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    audio = np.frombuffer(raw_frames, dtype=np.float32)

                # Downmix stereo to mono if needed
                if n_channels > 1:
                    audio = audio.reshape(-1, n_channels).mean(axis=1)

                # Resample to 16,000 Hz if needed
                if framerate != 16000 and len(audio) > 0:
                    target_len = int(len(audio) * 16000 / framerate)
                    audio = np.interp(
                        np.linspace(0, len(audio), target_len, endpoint=False),
                        np.arange(len(audio)),
                        audio,
                    ).astype(np.float32)

                return audio, 16000
    except Exception as e:
        raise ValueError(f"Failed to decode WAV file: {str(e)}")

@app.get("/api/health")
async def health_check():
    return {
        "status": "ready",
        "engine": "faster-whisper (CTranslate2 INT8)",
        "loaded_models": list(MODELS.keys()),
        "default_model": "base",
        "device": "cpu",
        "cpu_threads": cpu_threads,
        "languages": ["hindi", "english", "tamil"]
    }

@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    model_name: str = Form("base"),
    min_rms: float = Form(0.005)
):
    """
    Sub-second transcription powered by faster-whisper INT8.
    Applies Teacher Noise Gate to filter out low-volume room chatter.
    """
    start_time = time.time()
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty audio file received.")

        audio, sample_rate = decode_wav_to_float32(content)
        duration = len(audio) / sample_rate

        if duration < 0.2:
            return JSONResponse({
                "text": "",
                "language": "none",
                "noise_rejected": True,
                "message": "Audio too short (less than 0.2s).",
                "duration": round(duration, 2),
                "processing_time": 0.0,
            })

        # Calculate energy metrics for teacher noise gating
        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))

        # Server-side noise gate: reject low-amplitude classroom murmur
        # Real human speech has vocal transients (consonants); only reject when both RMS and peak are low
        if rms < min_rms and peak < (min_rms * 2.5):
            print(f"[Whisper STT] Filtered background noise: RMS={rms:.4f} < {min_rms:.4f}, Peak={peak:.4f}")
            return JSONResponse({
                "text": "",
                "language": "none",
                "noise_rejected": True,
                "message": f"Audio ignored as background noise (RMS: {rms:.4f} < threshold: {min_rms:.4f}). Teacher voice not detected.",
                "duration": round(duration, 2),
                "rms": round(rms, 4),
                "peak": round(peak, 4),
                "processing_time": round(time.time() - start_time, 3),
            })

        # Save last recording for diagnostic review
        try:
            debug_dir = os.path.join(os.path.dirname(__file__), "debug_audio")
            os.makedirs(debug_dir, exist_ok=True)
            with open(os.path.join(debug_dir, "last_received.wav"), "wb") as f:
                f.write(content)
        except Exception:
            pass

        # Retrieve selected faster-whisper model
        whisper_instance = get_whisper_model(model_name)

        # Build transcription kwargs optimized for maximum responsiveness and multilingual code-switching
        transcribe_kwargs = {
            "beam_size": 1,
            "best_of": 1,
            "temperature": 0.0,
            "without_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": True,
            "repetition_penalty": 1.15,
        }

        # Check for Multilingual Code-Switching modes
        is_tanglish = language in ["tanglish", "ta_en", "tamil_english", "tamil_eng"]
        is_hinglish = language in ["hinglish", "hi_en", "hindi_english", "hindi_eng"]
        is_code_switch = language in ["auto", "multilingual", "code_switch", "mixed"]

        if is_tanglish:
            # When mixed Tamil + English is spoken, forcing language="ta" enables Tamil script
            # for Tamil words and English alphabet for English loan words
            transcribe_kwargs["language"] = "ta"
            transcribe_kwargs["initial_prompt"] = TA_EN_PROMPT
        elif is_hinglish:
            transcribe_kwargs["language"] = "hi"
            transcribe_kwargs["initial_prompt"] = HI_EN_PROMPT
        elif is_code_switch:
            transcribe_kwargs["language"] = None
            transcribe_kwargs["initial_prompt"] = TRI_PROMPT
        elif language in ["hi", "hindi"]:
            transcribe_kwargs["language"] = "hi"
            transcribe_kwargs["initial_prompt"] = HI_EN_PROMPT
        elif language in ["ta", "tamil"]:
            transcribe_kwargs["language"] = "ta"
            transcribe_kwargs["initial_prompt"] = TA_EN_PROMPT
        elif language in ["en", "english"]:
            transcribe_kwargs["language"] = "en"

        print(f"[Whisper STT] Transcribing: model={model_name}, lang_req={language}, dur={duration:.2f}s, rms={rms:.4f}")
        segments, info = whisper_instance.transcribe(audio, **transcribe_kwargs)
        transcription = " ".join([segment.text for segment in segments]).strip()

        # Multi-script detection in the final recognized text
        has_english = bool(re.search(r'[a-zA-Z]{2,}', transcription))
        has_tamil = bool(re.search(r'[\u0b80-\u0bff]', transcription))
        has_hindi = bool(re.search(r'[\u0900-\u097f]', transcription))

        detected_scripts = []
        if has_english:
            detected_scripts.append("English")
        if has_tamil:
            detected_scripts.append("Tamil (தமிழ்)")
        if has_hindi:
            detected_scripts.append("Hindi (हिन्दी)")

        if not detected_scripts:
            if is_tanglish or language in ["ta", "tamil"]:
                detected_scripts.append("Tamil (தமிழ்)")
            elif is_hinglish or language in ["hi", "hindi"]:
                detected_scripts.append("Hindi (हिन्दी)")
            else:
                detected_scripts.append("English")

        if len(detected_scripts) > 1:
            detected_lang_code = "multi"
            language_label = " + ".join(detected_scripts)
        elif has_tamil or is_tanglish or language in ["ta", "tamil"]:
            detected_lang_code = "ta"
            language_label = "Tamil (தமிழ்)"
        elif has_hindi or is_hinglish or language in ["hi", "hindi"]:
            detected_lang_code = "hi"
            language_label = "Hindi (हिन्दी)"
        else:
            detected_lang_code = "en"
            language_label = "English"

        # ----- TTS Generation -----
        tts_audio_base64 = None
        # Meta MMS doesn't have a "multi" model, so default to english or tamil for tanglish
        tts_lang = "en"
        if "ta" in detected_lang_code or has_tamil:
            tts_lang = "ta"
        elif "hi" in detected_lang_code or has_hindi:
            tts_lang = "hi"
            
        if transcription:
            tts_out_path = os.path.join(os.path.dirname(__file__), "debug_audio", f"tts_out_{int(time.time())}.wav")
            # Synthesize speech
            print(f"[TTS] Generating speech in {tts_lang}...")
            if tts_engine.synthesize_speech(transcription, lang=tts_lang, output_path=tts_out_path):
                with open(tts_out_path, "rb") as f:
                    tts_audio_base64 = base64.b64encode(f.read()).decode("utf-8")
        # --------------------------

        proc_time = time.time() - start_time
        print(f"[Whisper STT] Result: '{transcription}' | lang={language_label} in {proc_time:.2f}s")

        return JSONResponse({
            "text": transcription,
            "language": detected_lang_code,
            "language_label": language_label,
            "languages_detected": [s.lower().split()[0] for s in detected_scripts],
            "is_multilingual": len(detected_scripts) > 1,
            "duration": round(duration, 2),
            "processing_time": round(proc_time, 3),
            "rms": round(rms, 4),
            "peak": round(peak, 4),
            "model_used": model_name,
            "noise_rejected": False,
            "tts_audio": tts_audio_base64
        })

    except Exception as e:
        print(f"[Transcribe Error] {e}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "message": "Transcription processing failed."}
        )

# Serve UI static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
async def serve_index():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Server running. Place index.html in static/"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
