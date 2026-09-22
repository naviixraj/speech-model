import io
import wave
import numpy as np
import urllib.request
import json
import time

def test_endpoints():
    print("Testing server endpoints...")
    # Test health
    try:
        req = urllib.request.Request("http://127.0.0.1:8000/api/health")
        with urllib.request.urlopen(req, timeout=5) as res:
            print("Health response:", res.status, res.read().decode())
    except Exception as e:
        print("Health failed:", e)

    # Generate a small 16kHz test WAV (sine tone)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        # 1 sec sine tone
        samples = (0.3 * 32767 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))).astype(np.int16)
        wf.writeframes(samples.tobytes())

    wav_bytes = buffer.getvalue()

    # Test transcribe endpoint using multipart
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n')
    body.extend(b'Content-Type: audio/wav\r\n\r\n')
    body.extend(wav_bytes)
    body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="language"\r\n\r\n')
    body.extend(b"en\r\n")

    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="min_rms"\r\n\r\n')
    body.extend(b"0.005\r\n")

    body.extend(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )

    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            result = json.loads(res.read().decode())
            print(f"Transcribe response ({time.time()-t0:.2f}s):", result)
    except Exception as e:
        print("Transcribe failed:", e)

    # Test 2: Quiet audio that should be rejected by teacher noise gate
    print("\nTesting background noise rejection...")
    quiet_buf = io.BytesIO()
    with wave.open(quiet_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        # very quiet noise (amplitude 0.0005)
        quiet_samples = (0.0005 * 32767 * np.random.randn(16000)).astype(np.int16)
        wf.writeframes(quiet_samples.tobytes())

    q_bytes = quiet_buf.getvalue()
    body_q = bytearray()
    body_q.extend(f"--{boundary}\r\n".encode())
    body_q.extend(b'Content-Disposition: form-data; name="file"; filename="quiet.wav"\r\n')
    body_q.extend(b'Content-Type: audio/wav\r\n\r\n')
    body_q.extend(q_bytes)
    body_q.extend(b"\r\n")

    body_q.extend(f"--{boundary}\r\n".encode())
    body_q.extend(b'Content-Disposition: form-data; name="min_rms"\r\n\r\n')
    body_q.extend(b"0.01\r\n")

    body_q.extend(f"--{boundary}--\r\n".encode())

    req_q = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=body_q,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )

    try:
        with urllib.request.urlopen(req_q, timeout=10) as res:
            result_q = json.loads(res.read().decode())
            print("Quiet audio response:", result_q)
            assert result_q.get("noise_rejected") is True
            print("Noise Gate rejection verified: SUCCESS!")
    except Exception as e:
        print("Quiet test failed:", e)

    # Test 3: Tiny model speed test
    print("\nTesting Tiny model speed...")
    body_tiny = bytearray()
    body_tiny.extend(f"--{boundary}\r\n".encode())
    body_tiny.extend(b'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n')
    body_tiny.extend(b'Content-Type: audio/wav\r\n\r\n')
    body_tiny.extend(wav_bytes)
    body_tiny.extend(b"\r\n")

    body_tiny.extend(f"--{boundary}\r\n".encode())
    body_tiny.extend(b'Content-Disposition: form-data; name="model_name"\r\n\r\n')
    body_tiny.extend(b"tiny\r\n")

    body_tiny.extend(f"--{boundary}--\r\n".encode())

    req_t = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=body_tiny,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )

    t_tiny = time.time()
    try:
        with urllib.request.urlopen(req_t, timeout=15) as res:
            res_t = json.loads(res.read().decode())
            print(f"Tiny model response ({time.time()-t_tiny:.3f}s):", res_t)
    except Exception as e:
        print("Tiny test failed:", e)

    # Test 4: Tamil language test
    print("\nTesting Tamil language endpoint...")
    body_ta = bytearray()
    body_ta.extend(f"--{boundary}\r\n".encode())
    body_ta.extend(b'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n')
    body_ta.extend(b'Content-Type: audio/wav\r\n\r\n')
    body_ta.extend(wav_bytes)
    body_ta.extend(b"\r\n")

    body_ta.extend(f"--{boundary}\r\n".encode())
    body_ta.extend(b'Content-Disposition: form-data; name="language"\r\n\r\n')
    body_ta.extend(b"ta\r\n")

    body_ta.extend(f"--{boundary}--\r\n".encode())

    req_ta = urllib.request.Request(
        "http://127.0.0.1:8000/api/transcribe",
        data=body_ta,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )

    try:
        with urllib.request.urlopen(req_ta, timeout=15) as res:
            res_ta = json.loads(res.read().decode())
            print("Tamil test response:", res_ta)
    except Exception as e:
        print("Tamil test failed:", e)

if __name__ == "__main__":
    test_endpoints()
