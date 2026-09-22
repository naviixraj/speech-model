// Whisper Small Speech-to-Text with Teacher Noise Gate & Left-Right Split UI

let audioContext = null;
let mediaStream = null;
let analyserNode = null;
let scriptProcessorNode = null;
let audioChunks = [];
let isRecording = false;
let animationFrameId = null;

// VAD & Noise Gate variables
let noiseThreshold = 28; // Percentage (0-100)
let speechStarted = false;
let silenceTimer = null;
let silenceTimeoutMs = 350; // 350ms instant VAD response after teacher stops speaking

// DOM Elements
const micBtn = document.getElementById('mic-btn');
const micIcon = document.getElementById('mic-icon');
const stopIcon = document.getElementById('stop-icon');
const modelSelect = document.getElementById('model-select');
const listeningIndicator = document.getElementById('listening-indicator');
const statusText = document.getElementById('status-text');
const gateStatePill = document.getElementById('gate-state-pill');
const volumeMeterFill = document.getElementById('volume-meter-fill');
const thresholdMarker = document.getElementById('threshold-marker');
const thresholdSlider = document.getElementById('threshold-slider');
const thresholdVal = document.getElementById('threshold-val');
const presetBtns = document.querySelectorAll('.preset-btn');
const serverStatus = document.getElementById('server-status');

// Output elements
const langSelect = document.getElementById('lang-select');
const detectedLangBadge = document.getElementById('detected-lang-badge');
const audioDurationBadge = document.getElementById('audio-duration-badge');
const latencyBadge = document.getElementById('latency-badge');
const transcriptBox = document.getElementById('transcript-box');
const placeholderMsg = document.getElementById('placeholder-msg');
const transcriptContent = document.getElementById('transcript-content');
const processingBanner = document.getElementById('processing-banner');
const filterWarning = document.getElementById('filter-warning');
const filterMsg = document.getElementById('filter-msg');
const recordAgainBtn = document.getElementById('record-again-btn');
const clearBtn = document.getElementById('clear-btn');
const copyBtn = document.getElementById('copy-btn');
const liveStreamLine = document.getElementById('live-stream-line');
const liveInterimText = document.getElementById('live-interim-text');

// Check backend health on load
async function checkBackendHealth() {
  try {
    const res = await fetch('/api/health');
    if (res.ok) {
      const data = await res.json();
      serverStatus.textContent = 'Ready (Whisper Small)';
      serverStatus.className = 'badge status-badge ready';
    } else {
      throw new Error('Server returned error');
    }
  } catch (err) {
    serverStatus.textContent = 'Server Offline';
    serverStatus.className = 'badge status-badge error';
  }
}

// Noise Gate Threshold Slider
function updateThreshold(val) {
  noiseThreshold = parseInt(val, 10);
  thresholdVal.textContent = `${noiseThreshold}%`;
  thresholdMarker.style.left = `${noiseThreshold}%`;

  presetBtns.forEach(btn => {
    btn.classList.toggle('active', parseInt(btn.dataset.val, 10) === noiseThreshold);
  });
}

thresholdSlider.addEventListener('input', (e) => {
  updateThreshold(e.target.value);
});

presetBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    const val = btn.dataset.val;
    thresholdSlider.value = val;
    updateThreshold(val);
  });
});

// VAD Silence Pause Buttons
const vadBtns = document.querySelectorAll('.vad-btn');
vadBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    vadBtns.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    silenceTimeoutMs = parseInt(btn.dataset.pause, 10);
  });
});

// Initialize audio capture
async function startListening() {
  try {
    // Web Audio constraints: enable echo cancellation & noise suppression
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: false // Prevent quiet background noise from getting amplified
      }
    });

    audioContext = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: 16000
    });

    const source = audioContext.createMediaStreamSource(mediaStream);
    analyserNode = audioContext.createAnalyser();
    analyserNode.fftSize = 512;
    analyserNode.smoothingTimeConstant = 0.25;

    // Buffer audio samples
    scriptProcessorNode = audioContext.createScriptProcessor(4096, 1, 1);
    audioChunks = [];
    speechStarted = false;

    scriptProcessorNode.onaudioprocess = (e) => {
      if (!isRecording) return;
      const inputBuffer = e.inputBuffer.getChannelData(0);
      audioChunks.push(new Float32Array(inputBuffer));
    };

    source.connect(analyserNode);
    analyserNode.connect(scriptProcessorNode);
    scriptProcessorNode.connect(audioContext.destination);

    isRecording = true;
    updateUIState('listening');
    filterWarning.classList.add('hidden');

    // Start live volume & teacher noise gate loop
    monitorVoiceActivity();

    // Start Instant Live Word Streaming ONLY when live_stream engine is selected
    if (modelSelect && modelSelect.value === 'live_stream') {
      startLiveRecognition();
    }

  } catch (err) {
    console.error('Microphone error:', err);
    alert('Microphone access was denied or is not available. Please allow microphone permissions in your browser.');
    updateUIState('idle');
  }
}

// Instant Live Word Streaming directly into Output
let liveRecognizer = null;
let currentLiveFinal = '';
let activeTurnEl = null;

function getOrCreateActiveTurn() {
  placeholderMsg.classList.add('hidden');
  transcriptContent.classList.remove('hidden');

  if (!activeTurnEl || !activeTurnEl.isConnected) {
    activeTurnEl = document.createElement('div');
    activeTurnEl.className = 'transcript-turn active-streaming-turn';
    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    activeTurnEl.innerHTML = `
      <span class="turn-tag">[${timeStr} • <span class="turn-lang-tag">Live</span>]</span>
      <p class="turn-text"><span class="turn-final"></span><span class="turn-interim"></span><span class="typing-cursor"></span></p>
    `;
    transcriptContent.appendChild(activeTurnEl);
  }
  return activeTurnEl;
}

function startLiveRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) return;

  try {
    if (liveRecognizer) {
      try { liveRecognizer.stop(); } catch (e) {}
    }

    liveRecognizer = new SpeechRecognition();
    liveRecognizer.continuous = true;
    liveRecognizer.interimResults = true;

    // Language setting
    const sel = langSelect.value;
    if (sel === 'hi' || sel === 'hinglish') {
      liveRecognizer.lang = 'hi-IN';
    } else if (sel === 'ta' || sel === 'tanglish') {
      liveRecognizer.lang = 'ta-IN';
    } else if (sel === 'en') {
      liveRecognizer.lang = 'en-IN';
    } else {
      liveRecognizer.lang = 'en-IN';
    }

    currentLiveFinal = '';
    activeTurnEl = null;

    liveRecognizer.onresult = (event) => {
      let sessionFinal = '';
      let sessionInterim = '';

      // Full loop over all results to ensure zero words are ever dropped
      for (let i = 0; i < event.results.length; ++i) {
        if (event.results[i].isFinal) {
          sessionFinal += event.results[i][0].transcript + ' ';
        } else {
          sessionInterim += event.results[i][0].transcript;
        }
      }

      const totalFinal = (currentLiveFinal + ' ' + sessionFinal).trim();
      const combinedActive = (totalFinal + ' ' + sessionInterim).trim();

      if (combinedActive.length > 0) {
        const turn = getOrCreateActiveTurn();
        const finalSpan = turn.querySelector('.turn-final');
        const interimSpan = turn.querySelector('.turn-interim');
        const langTag = turn.querySelector('.turn-lang-tag');

        finalSpan.textContent = totalFinal ? totalFinal + ' ' : '';
        interimSpan.textContent = sessionInterim.trim();

        // Detect language (Tamil, Hindi, English, or Mixed Code-Switching)
        const hasEnglish = /[a-zA-Z]{2,}/.test(combinedActive);
        const hasTamil = /[\u0B80-\u0BFF]/.test(combinedActive);
        const hasDevanagari = /[\u0900-\u097F]/.test(combinedActive);

        const scripts = [];
        if (hasEnglish) scripts.push('English');
        if (hasTamil) scripts.push('Tamil');
        if (hasDevanagari) scripts.push('Hindi');

        if (scripts.length > 1) {
          langTag.textContent = scripts.join(' + ');
          detectedLangBadge.textContent = '🌐 ' + scripts.join(' + ');
          detectedLangBadge.className = 'lang-tag multi';
        } else if (hasTamil || langSelect.value === 'ta') {
          langTag.textContent = 'Tamil';
          detectedLangBadge.textContent = '🇮🇳 Tamil (தமிழ்)';
          detectedLangBadge.className = 'lang-tag ta';
        } else if (hasDevanagari || langSelect.value === 'hi') {
          langTag.textContent = 'Hindi';
          detectedLangBadge.textContent = '🇮🇳 Hindi (हिन्दी)';
          detectedLangBadge.className = 'lang-tag hi';
        } else {
          langTag.textContent = 'English';
          detectedLangBadge.textContent = '🇬🇧 English';
          detectedLangBadge.className = 'lang-tag en';
        }

        latencyBadge.textContent = '0.00s (Live)';
        audioDurationBadge.textContent = 'Streaming';
        speechStarted = true;
        gateStatePill.textContent = 'Teacher Speaking';
        gateStatePill.className = 'gate-pill active-speech';

        transcriptBox.scrollTop = transcriptBox.scrollHeight;
      }
    };

    liveRecognizer.onerror = (e) => {
      console.warn('[Live Speech notice]:', e.error);
    };

    liveRecognizer.onend = () => {
      if (isRecording && modelSelect && modelSelect.value === 'live_stream') {
        try { liveRecognizer.start(); } catch (err) {}
      }
    };

    liveRecognizer.start();
  } catch (err) {
    console.warn('Live SpeechRecognition not started:', err);
  }
}

// Voice Activity Detection & Teacher Noise Gate Loop
function monitorVoiceActivity() {
  const pcmBuffer = new Float32Array(analyserNode.fftSize);

  function loop() {
    if (!isRecording) return;

    analyserNode.getFloatTimeDomainData(pcmBuffer);

    // Compute RMS amplitude
    let sumSquares = 0;
    for (let i = 0; i < pcmBuffer.length; i++) {
      sumSquares += pcmBuffer[i] * pcmBuffer[i];
    }
    const rms = Math.sqrt(sumSquares / pcmBuffer.length);
    
    // Scale RMS to 0 - 100% volume level
    // Regular teacher speech is ~0.04 - 0.20 RMS; background noise is < 0.015
    const volumePercent = Math.min(100, Math.round(rms * 320));

    // Update UI Meter
    volumeMeterFill.style.width = `${volumePercent}%`;

    if (volumePercent >= noiseThreshold) {
      // TEACHER SPEAKING (LOUD) - Exceeds Noise Gate
      volumeMeterFill.classList.add('loud');
      gateStatePill.textContent = 'Teacher Speaking';
      gateStatePill.className = 'gate-pill active-speech';
      updateUIState('teacher-speaking');

      speechStarted = true;

      // Reset any active silence timer because teacher is currently speaking
      if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
      }
    } else {
      // BELOW THRESHOLD (Background chatter or silence)
      volumeMeterFill.classList.remove('loud');

      if (speechStarted) {
        // Teacher was speaking, now paused -> trigger VAD timer
        gateStatePill.textContent = 'Silence Detected';
        gateStatePill.className = 'gate-pill ignored';

        if (!silenceTimer) {
          const effectiveTimeout = (modelSelect && modelSelect.value === 'live_stream')
            ? Math.max(1800, silenceTimeoutMs)
            : silenceTimeoutMs;

          silenceTimer = setTimeout(() => {
            // Teacher stopped speaking -> auto transcribe!
            stopListeningAndProcess();
          }, effectiveTimeout);
        }
      } else {
        // Teacher hasn't spoken loudly yet -> ignore room noise
        if (volumePercent > 4) {
          gateStatePill.textContent = 'Noise Filtered';
          gateStatePill.className = 'gate-pill ignored';
        } else {
          gateStatePill.textContent = 'Listening...';
          gateStatePill.className = 'gate-pill muted';
        }
        updateUIState('listening');
      }
    }

    animationFrameId = requestAnimationFrame(loop);
  }

  loop();
}

// Stop listening and send WAV audio to server
async function stopListeningAndProcess() {
  if (!isRecording) return;
  isRecording = false;

  if (silenceTimer) {
    clearTimeout(silenceTimer);
    silenceTimer = null;
  }

  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
  }

  // Close media tracks
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
  }
  if (audioContext && audioContext.state !== 'closed') {
    audioContext.close();
  }

  volumeMeterFill.style.width = '0%';
  volumeMeterFill.classList.remove('loud');
  gateStatePill.textContent = 'Standby';
  gateStatePill.className = 'gate-pill muted';

  if (liveRecognizer) {
    try { liveRecognizer.stop(); } catch (e) {}
    liveRecognizer = null;
  }

  // If in Live Instant Stream mode, finalize the active turn cleanly in place!
  if (modelSelect && modelSelect.value === 'live_stream') {
    let finishedTurnEl = null;
    if (activeTurnEl) {
      const cursor = activeTurnEl.querySelector('.typing-cursor');
      if (cursor) cursor.remove();
      activeTurnEl.classList.remove('active-streaming-turn');

      const finalSpan = activeTurnEl.querySelector('.turn-final');
      const interimSpan = activeTurnEl.querySelector('.turn-interim');
      const fullSentence = ((finalSpan ? finalSpan.textContent : '') + ' ' + (interimSpan ? interimSpan.textContent : '')).trim();

      const turnText = activeTurnEl.querySelector('.turn-text');
      if (turnText) {
        turnText.textContent = fullSentence;
      }

      const langTag = activeTurnEl.querySelector('.turn-lang-tag');
      const hasEnglish = /[a-zA-Z]{2,}/.test(fullSentence);
      const hasTamil = /[\u0B80-\u0BFF]/.test(fullSentence);
      const hasDevanagari = /[\u0900-\u097F]/.test(fullSentence);

      const scripts = [];
      if (hasEnglish) scripts.push('English');
      if (hasTamil) scripts.push('Tamil');
      if (hasDevanagari) scripts.push('Hindi');

      if (scripts.length > 1) {
        if (langTag) langTag.textContent = scripts.join(' + ');
        detectedLangBadge.textContent = '🌐 ' + scripts.join(' + ');
        detectedLangBadge.className = 'lang-tag multi';
      } else if (hasTamil || langSelect.value === 'ta') {
        if (langTag) langTag.textContent = 'Tamil';
        detectedLangBadge.textContent = '🇮🇳 Tamil (தமிழ்)';
        detectedLangBadge.className = 'lang-tag ta';
      } else if (hasDevanagari || langSelect.value === 'hi') {
        if (langTag) langTag.textContent = 'Hindi';
        detectedLangBadge.textContent = '🇮🇳 Hindi (हिन्दी)';
        detectedLangBadge.className = 'lang-tag hi';
      } else {
        if (langTag) langTag.textContent = 'English';
        detectedLangBadge.textContent = '🇬🇧 English';
        detectedLangBadge.className = 'lang-tag en';
      }

      if (fullSentence.length === 0) {
        activeTurnEl.remove();
      } else {
        finishedTurnEl = activeTurnEl;
      }
      activeTurnEl = null;
    }

    if (liveStreamLine) liveStreamLine.classList.add('hidden');
    if (liveInterimText) liveInterimText.textContent = '';
    currentLiveFinal = '';
    updateUIState('idle');
    // Live Stream mode is complete and committed cleanly in place.
    return;
  }

  // Check if any audio was captured
  if (audioChunks.length === 0) {
    updateUIState('idle');
    return;
  }

  updateUIState('processing');
  processingBanner.classList.remove('hidden');

  // Convert raw Float32 chunks into a single 16kHz WAV Blob
  const wavBlob = encodeWAV(audioChunks, 16000);
  await sendAudioToServer(wavBlob);
}

// Convert Float32Array PCM chunks into 16-bit Mono WAV Blob
function encodeWAV(chunks, sampleRate) {
  let totalLength = 0;
  for (let i = 0; i < chunks.length; i++) {
    totalLength += chunks[i].length;
  }

  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    merged.set(chunks[i], offset);
    offset += chunks[i].length;
  }

  // Create 44-byte WAV header + 16-bit PCM data
  const buffer = new ArrayBuffer(44 + merged.length * 2);
  const view = new DataView(buffer);

  // RIFF chunk descriptor
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + merged.length * 2, true);
  writeString(view, 8, 'WAVE');

  // fmt sub-chunk
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true); // Subchunk1Size (16 for PCM)
  view.setUint16(20, 1, true);  // AudioFormat (1 for PCM)
  view.setUint16(22, 1, true);  // NumChannels (1 mono)
  view.setUint32(24, sampleRate, true); // SampleRate
  view.setUint32(28, sampleRate * 2, true); // ByteRate
  view.setUint16(32, 2, true);  // BlockAlign (1 channel * 2 bytes)
  view.setUint16(34, 16, true); // BitsPerSample (16 bits)

  // data sub-chunk
  writeString(view, 36, 'data');
  view.setUint32(40, merged.length * 2, true);

  // Write 16-bit PCM samples
  let pcmOffset = 44;
  for (let i = 0; i < merged.length; i++, pcmOffset += 2) {
    let s = Math.max(-1, Math.min(1, merged[i]));
    view.setInt16(pcmOffset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }

  return new Blob([view], { type: 'audio/wav' });
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

// Update metadata badges helper
function updateMetadataBadges(data) {
  if (data.language === 'multi' || data.is_multilingual) {
    detectedLangBadge.textContent = `🌐 ${data.language_label || 'Mixed Multilingual'}`;
    detectedLangBadge.className = 'lang-tag multi';
  } else if (data.language === 'ta') {
    detectedLangBadge.textContent = `🇮🇳 ${data.language_label || 'Tamil (தமிழ்)'}`;
    detectedLangBadge.className = 'lang-tag ta';
  } else if (data.language === 'hi') {
    detectedLangBadge.textContent = `🇮🇳 ${data.language_label || 'Hindi (हिन्दी)'}`;
    detectedLangBadge.className = 'lang-tag hi';
  } else if (data.language === 'en') {
    detectedLangBadge.textContent = '🇬🇧 English';
    detectedLangBadge.className = 'lang-tag en';
  } else {
    detectedLangBadge.textContent = data.language_label || data.language || 'Unknown';
    detectedLangBadge.className = 'lang-tag';
  }

  audioDurationBadge.textContent = `${data.duration}s`;
  latencyBadge.textContent = `${data.processing_time}s`;
}

// Send WAV audio to Whisper API
async function sendAudioToServer(wavBlob, targetTurnEl = null) {
  const selectedLang = langSelect.value;
  const selectedModel = (modelSelect && modelSelect.value !== 'live_stream') ? modelSelect.value : 'base';
  // Standard human voice threshold (0.002 to 0.007) - never blocks normal speech
  const minRmsThreshold = 0.002 + (noiseThreshold / 100) * 0.008;

  const formData = new FormData();
  formData.append('file', wavBlob, 'recording.wav');
  formData.append('language', selectedLang);
  formData.append('model_name', selectedModel);
  formData.append('min_rms', minRmsThreshold.toString());

  try {
    const response = await fetch('/api/transcribe', {
      method: 'POST',
      body: formData
    });

    const data = await response.json();

    processingBanner.classList.add('hidden');
    updateUIState('idle');

    if (data.noise_rejected) {
      if (!targetTurnEl) {
        filterMsg.textContent = data.message || 'Background noise ignored. Please speak louder to activate teacher detection.';
        filterWarning.classList.remove('hidden');
      }
      return;
    }

    if (data.text && data.text.trim().length > 0) {
      if (targetTurnEl) {
        // Refine existing live streaming turn with high-accuracy Whisper multi-script output
        const turnText = targetTurnEl.querySelector('.turn-text');
        if (turnText) {
          turnText.textContent = data.text;
        }
        const langTag = targetTurnEl.querySelector('.turn-lang-tag');
        if (langTag) {
          langTag.textContent = data.language_label || 'Mixed';
        }
        updateMetadataBadges(data);
      } else {
        displayRecognizedText(data);
      }
    } else if (!targetTurnEl) {
      filterMsg.textContent = 'No clear speech detected. Try speaking closer to the microphone.';
      filterWarning.classList.remove('hidden');
    }

  } catch (err) {
    console.error('Transcription error:', err);
    processingBanner.classList.add('hidden');
    updateUIState('idle');
    if (!targetTurnEl) {
      filterMsg.textContent = 'Connection error with Whisper server.';
      filterWarning.classList.remove('hidden');
    }
  }
}

// Display recognized speech in the right container
function displayRecognizedText(data) {
  placeholderMsg.classList.add('hidden');
  transcriptContent.classList.remove('hidden');

  updateMetadataBadges(data);

  // Append new recognized text turn
  const turnEl = document.createElement('div');
  turnEl.className = 'transcript-turn';

  const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  let langLabel = data.language_label || 'English';
  if (data.language === 'ta') langLabel = 'Tamil';
  else if (data.language === 'hi') langLabel = 'Hindi';
  else if (data.language === 'multi') langLabel = data.language_label || 'Mixed';

  turnEl.innerHTML = `
    <span class="turn-tag">[${timeStr} • <span class="turn-lang-tag">${langLabel}</span>]</span>
    <p class="turn-text">${escapeHtml(data.text)}</p>
  `;

  transcriptContent.appendChild(turnEl);
  // Auto-scroll to latest turn
  transcriptBox.scrollTop = transcriptBox.scrollHeight;
}

// UI State management
function updateUIState(state) {
  if (state === 'listening') {
    micBtn.classList.add('recording');
    micIcon.classList.add('hidden');
    stopIcon.classList.remove('hidden');
    listeningIndicator.className = 'listening-indicator listening';
    statusText.textContent = 'Listening for teacher’s voice…';
  } else if (state === 'teacher-speaking') {
    micBtn.classList.add('recording');
    micIcon.classList.add('hidden');
    stopIcon.classList.remove('hidden');
    listeningIndicator.className = 'listening-indicator teacher-speaking';
    statusText.textContent = 'Teacher speaking (Capturing)…';
  } else if (state === 'processing') {
    micBtn.classList.remove('recording');
    micIcon.classList.remove('hidden');
    stopIcon.classList.add('hidden');
    listeningIndicator.className = 'listening-indicator processing';
    statusText.textContent = 'Processing with Whisper Small…';
  } else {
    // Idle
    micBtn.classList.remove('recording');
    micIcon.classList.remove('hidden');
    stopIcon.classList.add('hidden');
    listeningIndicator.className = 'listening-indicator idle';
    statusText.textContent = 'Click microphone to start';
  }
}

// Click microphone button
micBtn.addEventListener('click', () => {
  if (isRecording) {
    // User clicks again to manually stop and process
    stopListeningAndProcess();
  } else {
    startListening();
  }
});

// Clear button
clearBtn.addEventListener('click', () => {
  transcriptContent.innerHTML = '';
  transcriptContent.classList.add('hidden');
  placeholderMsg.classList.remove('hidden');
  if (liveStreamLine) liveStreamLine.classList.add('hidden');
  if (liveInterimText) liveInterimText.textContent = '';
  currentLiveFinal = '';
  detectedLangBadge.textContent = '—';
  detectedLangBadge.className = 'lang-tag none';
  audioDurationBadge.textContent = '—';
  latencyBadge.textContent = '—';
  filterWarning.classList.add('hidden');
});

// Record Again button
recordAgainBtn.addEventListener('click', () => {
  filterWarning.classList.add('hidden');
  if (isRecording) {
    stopListeningAndProcess();
  }
  // Immediately start listening for a fresh turn
  startListening();
});

// Copy button
copyBtn.addEventListener('click', () => {
  const turns = transcriptContent.querySelectorAll('p');
  if (turns.length === 0) return;

  const fullText = Array.from(turns).map(p => p.textContent).join('\n\n');
  navigator.clipboard.writeText(fullText).then(() => {
    const originalText = copyBtn.innerHTML;
    copyBtn.innerHTML = `
      <svg class="btn-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <polyline points="20 6 9 17 4 12"></polyline>
      </svg>
      Copied!
    `;
    setTimeout(() => {
      copyBtn.innerHTML = originalText;
    }, 2000);
  });
});

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

// Initial check
checkBackendHealth();
updateThreshold(noiseThreshold);
