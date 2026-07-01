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