import torchaudio
import torch

SR = 16000

def load_audio(path):
    """Load, resample, and convert to mono. Returns raw waveform (1, num_samples)."""
    waveform, sr = torchaudio.load(path)
    
    if sr != SR:
        waveform = torchaudio.functional.resample(waveform, sr, SR)
    
    # stereo to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(0, keepdim=True)
    
    return waveform

def pre_processor(path, mel_transform, db_transform):
    """Full preprocessing pipeline: load + mel spectrogram. Returns (1, 1, n_mels, frames)."""
    waveform = load_audio(path)
    
    waveform_mel = mel_transform(waveform)
    waveform_mel_db = db_transform(waveform_mel)
    
    waveform_mel_db = waveform_mel_db.unsqueeze(1)
    
    return waveform_mel_db
