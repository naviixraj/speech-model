import io
import sys
import wave
import json
import time
import urllib.request
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def test_code_switch_endpoint():
    print("[1] Testing /api/health...")
    req = urllib.request.Request("http://127.0.0.1:8000/api/health")
    with urllib.request.urlopen(req, timeout=5) as res:
        health_data = json.loads(res.read().decode("utf-8"))
        print("  Health status:", health_data)
        assert health_data.get("status") == "ready"
        assert "tamil" in health_data.get("languages", [])

    print("\n[2] Testing /api/transcribe with multilingual code-switching...")
    # Generate a synthetic 16kHz WAV audio (simulating 1.5s audio signal)
    duration_sec = 1.5
    sample_rate = 16000
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Moderate speech-like acoustic frequencies (250Hz + 800Hz formants)
    signal = 0.25 * np.sin(2 * np.pi * 250 * t) + 0.15 * np.sin(2 * np.pi * 800 * t)
    pcm16 = (signal * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    wav_bytes = buf.getvalue()

    boundary = "----TestBoundaryCS987654"
    body = bytearray()
    # File
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="file"; filename="code_switch_test.wav"\r\n')
    body.extend(b'Content-Type: audio/wav\r\n\r\n')
    body.extend(wav_bytes)
    body.extend(b"\r\n")

    # Language = tanglish (Mixed Tamil + English)
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="language"\r\n\r\n')
    body.extend(b"tanglish\r\n")

    # Model = base
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="model_name"\r\n\r\n')
    body.extend(b"base\r\n")

    # Min RMS
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="min_rms"\r\n\r\n')
    body.extend(b"0.005\r\n")

    body.extend(f"--{boundary}--\r\n".encode())

    t0 = time.time()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )

    with urllib.request.urlopen(req, timeout=30) as res:
        result = json.loads(res.read().decode("utf-8"))
        elapsed = time.time() - t0
        print(f"  Tanglish transcription response received in {elapsed:.3f}s:")
        print("  Payload:", json.dumps(result, indent=2, ensure_ascii=False))
        assert "text" in result
        assert "language_label" in result
        assert "Tamil" in result.get("language_label")
        assert result.get("noise_rejected") is False

    print("\n[3] Testing Teacher Noise Gate (Background chatter rejection)...")
    # Low RMS audio (< 0.002)
    quiet_signal = (0.001 * 32767 * np.random.randn(int(sample_rate * 1.0))).astype(np.int16)
    q_buf = io.BytesIO()
    with wave.open(q_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(quiet_signal.tobytes())
    quiet_bytes = q_buf.getvalue()

    q_body = bytearray()
    q_body.extend(f"--{boundary}\r\n".encode())
    q_body.extend(b'Content-Disposition: form-data; name="file"; filename="quiet.wav"\r\n')
    q_body.extend(b'Content-Type: audio/wav\r\n\r\n')
    q_body.extend(quiet_bytes)
    q_body.extend(b"\r\n")

    q_body.extend(f"--{boundary}\r\n".encode())
    q_body.extend(b'Content-Disposition: form-data; name="min_rms"\r\n\r\n')
    q_body.extend(b"0.010\r\n")
    q_body.extend(f"--{boundary}--\r\n".encode())

    q_req = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=q_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(q_req, timeout=10) as res:
        q_res = json.loads(res.read().decode("utf-8"))
        print("  Noise gate response:", q_res)
        assert q_res.get("noise_rejected") is True
        print("  Noise gate successfully rejected low amplitude sound!")

    print("\n[SUCCESS] All code-switch endpoint tests PASSED successfully!")

if __name__ == "__main__":
    test_code_switch_endpoint()
