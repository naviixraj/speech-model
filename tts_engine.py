import os
import torch
import soundfile as sf
from transformers import VitsModel, AutoTokenizer

# Dictionary to cache loaded models and tokenizers
_models = {}
_tokenizers = {}

# Map our language codes to Meta MMS model IDs
LANG_TO_MODEL = {
    'en': 'facebook/mms-tts-eng',
    'ta': 'facebook/mms-tts-tam',
    'hi': 'facebook/mms-tts-hin',
    'sat': 'facebook/mms-tts-sat',  # Santali
    'unw': 'facebook/mms-tts-unw',  # Mundari
    'hoc': 'facebook/mms-tts-hoc',  # Ho
}

def get_model(lang):
    if lang not in LANG_TO_MODEL:
        print(f"Warning: TTS Language '{lang}' not strictly supported by MMS mapping. Falling back to English.")
        lang = 'en'
    
    model_id = LANG_TO_MODEL[lang]
    
    if lang not in _models:
        print(f"[TTS] Loading model for {lang} ({model_id})...")
        _tokenizers[lang] = AutoTokenizer.from_pretrained(model_id)
        _models[lang] = VitsModel.from_pretrained(model_id)
        print(f"[TTS] Loaded {lang} model successfully.")
        
    return _models[lang], _tokenizers[lang]

def synthesize_speech(text, lang='en', output_path='output.wav'):
    """
    Synthesize speech using Meta MMS and save to output_path.
    Returns the absolute path to the generated wav file.
    """
    # Quick fix to prevent sending empty text to TTS
    if not text or not text.strip():
        return None

    try:
        # For non-English languages, MMS TTS requires Romanized text via uroman
        if lang != 'en':
            import uroman as ur
            u_instance = ur.Uroman()
            text = u_instance.romanize_string(text)
            print(f"[TTS] Romanized text for MMS: {text}")

        model, tokenizer = get_model(lang)
        
        # Tokenize the text
        inputs = tokenizer(text, return_tensors="pt")
        
        # Generate audio
        with torch.no_grad():
            output = model(**inputs).waveform
            
        # Extract audio data and sample rate
        audio_data = output.squeeze().numpy()
        sample_rate = model.config.sampling_rate
        
        # Save to file using soundfile
        sf.write(output_path, audio_data, sample_rate)
        
        return output_path
    except Exception as e:
        print(f"[TTS Error] Failed to generate audio: {e}")
        return None

# Simple test if run directly
if __name__ == "__main__":
    print("Testing English TTS...")
    synthesize_speech("Hello, this is a test of the Meta MMS TTS system.", lang="en", output_path="test_en.wav")
    print("Testing Tamil TTS...")
    synthesize_speech("வணக்கம், இது எப்படி வேலை செய்கிறது?", lang="ta", output_path="test_ta.wav")
    print("Done!")
