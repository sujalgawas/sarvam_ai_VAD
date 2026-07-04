# Technical Assessment: Voice Activity Detection (VAD) Pipeline

## Overview
As an ML Engineer, your first preprocessing step before passing audio to an Automatic Speech Recognition (ASR) model is stripping out the silence and background noise. 

Your objective is to build a highly accurate, noise-resistant Voice Activity Detection (VAD) Python library from scratch (or intelligently utilizing lower-level open-source libraries).

## Core Requirements

1. **The Core Function:**
   You must expose a primary function `detect_speech(audio_path: str) -> list[dict]`.
   * **Input:** A string path to a `.wav` file (16kHz, mono).
   * **Output:** A list of dictionaries representing the start and end timestamps (in seconds) of detected speech segments.
   * *Example Output:* `[{"start": 0.50, "end": 2.15}, {"start": 3.40, "end": 5.00}]`

2. **Noise Handling:**
   Raw audio is never clean. Your pipeline must include some form of noise-reduction or robust thresholding before classifying a frame as speech.

3. **Modularity:**
   Do not write a single 200-line script. Separate your logic (e.g., File I/O, Preprocessing/Denoising, VAD Scoring, Post-processing/Smoothing).

## Rules of Engagement

* **Time Limit:** 3 Hours.
* **Allowed Resources:** Google, Documentation, Open-source libraries (`webrtcvad`, `scipy`, `numpy`, `librosa`, etc.), and **LLMs (ChatGPT, Gemini, etc.)**.
* **Prohibited Resources:** External cloud APIs (Google Speech-to-Text, AWS Transcribe, OpenAI Whisper, etc.). Everything must run locally.

## Evaluation Criteria

1. **Accuracy & Robustness (50%):** Does it filter out static noise while preserving actual signal?
2. **Code Quality & Architecture (20%):** Is it typed? Is it object-oriented or cleanly functional?
3. **Speed (10%):** Does it process a 10-second audio file in milliseconds? 
4. **Documentation (10%):** A brief explanation of your approach.
5. **Future Improvements (10%):** A short write-up on what you would do with 2 weeks instead of 3 hours.

## The Testing Environment

Since you do not have the 50 hidden audio files, use the script below to generate a synthetic test `.wav` file. It creates 10 seconds of static noise, with two distinct 2-second "beeps" (simulating speech/signal).

**Step 1: Run this to generate `test_audio.wav`**
```python
import numpy as np
import scipy.io.wavfile as wav

def generate_test_audio(filename="test_audio.wav"):
    sample_rate = 16000
    duration = 10.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # 1. Generate background noise (Gaussian)
    noise = np.random.normal(0, 0.05, len(t))
    
    # 2. Add "Speech" (A 440Hz tone) from 2.0s to 4.0s
    signal1 = np.where((t >= 2.0) & (t <= 4.0), 0.5 * np.sin(2 * np.pi * 440 * t), 0)
    
    # 3. Add "Speech" (A 440Hz tone) from 7.0s to 8.5s
    signal2 = np.where((t >= 7.0) & (t <= 8.5), 0.5 * np.sin(2 * np.pi * 440 * t), 0)
    
    # Combine and normalize
    audio = noise + signal1 + signal2
    audio = np.int16(audio / np.max(np.abs(audio)) * 32767)
    
    wav.write(filename, sample_rate, audio)
    print(f"Generated {filename}")

if __name__ == "__main__":
    generate_test_audio()
```

# Gemini's recommenations to make it better

1. Remove x.mean(dim=1) to output dense frame-level ($10\text{ms}$) predictions.

2. Change the GRU to bidirectional=False and pass the hidden state tensor h across sequential chunks for streaming inference.

3. Replace Log-Mel scaling (AmplitudeToDB) with PCEN to eliminate fan noise.