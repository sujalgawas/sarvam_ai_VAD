import torchaudio
import torch
import torch.nn.functional as F
from model import load_model
from preprocessor import load_audio, SR
from inference import predict

MODEL = load_model()

MODEL = torch.quantization.quantize_dynamic(
    MODEL,
    {torch.nn.GRU, torch.nn.Linear},
    dtype=torch.qint8,
)


MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_mels=64, n_fft=512, hop_length=160
)
DB_TRANSFORM  = torchaudio.transforms.AmplitudeToDB()

CHUNK_DUR     = 1.0
TARGET_FRAMES = 101


def _median_smooth(preds, k=3):
    half   = k // 2
    result = []
    for i in range(len(preds)):
        window = preds[max(0, i - half): i + half + 1]
        result.append(sorted(window)[len(window) // 2])
    return result


def chunk_audio(waveform):
    chunk_size = int(CHUNK_DUR * SR)
    chunks     = torch.split(waveform, chunk_size, dim=1)

    batch = torch.stack([
        F.pad(c, (0, chunk_size - c.shape[1])) if c.shape[1] < chunk_size else c
        for c in chunks
    ], dim=0)                                       

    mels = MEL_TRANSFORM(batch)                     
    mels = DB_TRANSFORM(mels)

    t = mels.shape[-1]
    if t > TARGET_FRAMES:
        mels = mels[..., :TARGET_FRAMES]
    elif t < TARGET_FRAMES:
        mels = F.pad(mels, (0, TARGET_FRAMES - t))

    device = MODEL.device if hasattr(MODEL, 'device') else next(MODEL.parameters()).device
    mels   = mels.to(device)

    with torch.inference_mode():
        logits = MODEL(mels)                        
        preds  = logits.argmax(dim=1).tolist()      

    preds = _median_smooth(preds, k=3)

    clean_chunks = []
    for i, (chunk, pred) in enumerate(zip(chunks, preds)):
        label = "SPEECH" if pred == 1 else "NOISE"
        print(f"  [{i:02d}] {i:.1f}s – {i+1:.1f}s → {label}")

        if pred == 0:
            clean_chunks.append(torch.zeros_like(chunk))
        else:
            clean_chunks.append(chunk)

    return clean_chunks


def pipeline(input_path, output_path):
    waveform    = load_audio(path=input_path)
    output      = chunk_audio(waveform=waveform)
    clean_audio = torch.cat(output, dim=1)
    torchaudio.save(output_path, clean_audio, SR)
    return f"Pipeline complete, saved at {output_path}"


if __name__ == '__main__':
    import os, time

    input_path  = os.path.abspath("test3.wav")
    output_path = os.path.abspath("output.wav")

    print(os.path.exists(input_path))

    start = time.perf_counter()
    print(pipeline(input_path=input_path, output_path=output_path))
    end   = time.perf_counter()
    print(f"Took {end - start:.3f} seconds")