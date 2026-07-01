import torchaudio

waveform, sr = torchaudio.load('test_audio.wav')

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate = sr, 
    n_mels=128
)

mel_spec = mel_transform(waveform)

print(mel_spec.shape)