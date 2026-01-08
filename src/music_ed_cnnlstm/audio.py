import numpy as np
import librosa

def load_audio(path: str, sr: int = 22050, mono: bool = True) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=mono)
    return y, sr

def normalize_audio(y: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    peak = np.max(np.abs(y)) + eps
    return y / peak

def trim_silence(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt

def logmel(y: np.ndarray, sr: int = 22050, n_fft: int = 2048, hop: int = 512, n_mels: int = 128) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=2.0)
    logS = librosa.power_to_db(S, ref=np.max)
    return logS.astype(np.float32)  # [n_mels, frames]
