"""소리: wav 읽기·쓰기, 리샘플, 길이 맞추기, 로그 멜 스펙트로그램 (numpy만 — 설치형·웹(Pyodide)이 같은 값).

순서: wav 읽기(PCM 8·16·24·32비트, float32/64, 채널 평균) → 직류 빼기 → 8 kHz로 리샘플(FFT 방식)
      → 길이 맞추기(fit: 짧으면 가운데 두고 0 채움, 길면 소리 에너지가 가장 큰 구간) → STFT 파워 → 멜 필터 32칸
      → dB (클립 최대가 0 dB, 바닥 -60 dB).
모델 입력은 (멜 32칸, 시간 칸)을 '채널 32개의 시계열'로 넣는다 (채널 0 = 가장 낮은 멜 칸). 1초 = 시간 32칸 (hop 250).
듣는 소리는 모델이 본 그 토막 (길이를 맞춘 8 kHz PCM, int16).
"""
from __future__ import annotations

import base64
import struct
from pathlib import Path
from typing import Optional

import numpy as np

SR = 8000                 # 맞출 표본화율
N_FFT = 256               # 창 길이 32 ms
N_MELS = 32               # 멜 칸 (= 모델 입력의 채널)
FRAMES_PER_SECOND = 32    # 시간 칸: 1초에 32칸 → hop = 250 (31.25 ms)
FMIN = 20.0
TOP_DB = 60.0             # 클립 최대에서 이만큼 아래가 바닥
AMIN = 1e-10
SECONDS = (0.5, 1.0, 2.0, 4.0, 8.0)   # 고를 수 있는 길이
ENV_POINTS = 600          # 화면의 파형 봉우리 수
MAX_FILES = 20000         # 폴더 하나에서 읽는 wav 수 한도
MAX_BYTES = 6 * 1024 ** 3     # 메모리 한도 (샘플 수 × (멜 칸 × 시간 칸 × 8 + 토막 PCM 2바이트))
WAV_EXT = ".wav"
JUNK = {"thumbs.db", "desktop.ini", ".ds_store"}
CHUNK = 256               # 로그 멜을 한 번에 계산하는 토막 수 (메모리)


# ------------------------------------------------------------------ wav 읽기·쓰기
def read_wav(data) -> tuple:
    """bytes 또는 경로 → (float64 모노 [-1, 1], 표본화율). RIFF/WAVE의 PCM(1)·IEEE float(3)·EXTENSIBLE(0xFFFE)."""
    if not isinstance(data, (bytes, bytearray)):
        with open(data, "rb") as f:
            data = f.read()
    b = memoryview(data)
    if bytes(b[:4]) != b"RIFF" or bytes(b[8:12]) != b"WAVE":
        raise ValueError("wav(RIFF/WAVE) 파일이 아님")
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(b):
        cid, size = bytes(b[pos:pos + 4]), struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]     # SubFormat GUID의 앞 2바이트
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            raw = bytes(body)
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        raise ValueError("fmt 또는 data 덩어리가 없음")
    tag, ch, sr, bits = fmt
    if ch < 1 or sr < 1 or bits < 8:
        raise ValueError("wav 머리 정보가 맞지 않음")
    width = bits // 8
    raw = raw[:len(raw) - len(raw) % (width * ch)]
    if tag == 3:
        if bits not in (32, 64):
            raise ValueError(f"{bits}비트 float wav는 못 읽음")
        x = np.frombuffer(raw, "<f4" if bits == 32 else "<f8").astype(np.float64)
    elif tag == 1:
        if bits == 8:
            x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
        elif bits == 16:
            x = np.frombuffer(raw, "<i2") / 32768.0
        elif bits == 24:
            u = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            v = u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16)
            x = np.where(v >= 1 << 23, v - (1 << 24), v) / float(1 << 23)
        elif bits == 32:
            x = np.frombuffer(raw, "<i4") / 2147483648.0
        else:
            raise ValueError(f"{bits}비트 PCM은 못 읽음")
    else:
        raise ValueError(f"wav 형식 {tag}은 못 읽음 (PCM·float만)")
    x = np.asarray(x, np.float64).reshape(-1, ch).mean(1)      # 채널 평균 → 모노
    return x, int(sr)


def write_wav(x, sr: int, bits: int = 16, channels: int = 1, float_: bool = False) -> bytes:
    """float [-1, 1] (또는 int16) → wav bytes (PCM 8·16·24비트 또는 float32)."""
    x = np.asarray(x)
    if x.dtype.kind in "iu":
        x = x.astype(np.float64) / 32768.0
    x = np.repeat(np.asarray(x, np.float64)[:, None], channels, 1).ravel()
    if float_:
        raw, tag, bits = x.astype("<f4").tobytes(), 3, 32
    elif bits == 8:
        raw, tag = np.clip(np.round(x * 128 + 128), 0, 255).astype(np.uint8).tobytes(), 1
    elif bits == 16:
        raw, tag = np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes(), 1
    elif bits == 24:
        v = np.clip(np.round(x * (1 << 23)), -(1 << 23), (1 << 23) - 1).astype(np.int64) & 0xFFFFFF
        raw, tag = np.stack([v & 255, (v >> 8) & 255, v >> 16], 1).astype(np.uint8).tobytes(), 1
    else:
        raise ValueError(bits)
    w = bits // 8
    fmt = struct.pack("<HHIIHH", tag, channels, sr, sr * channels * w, channels * w, bits)
    return (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(raw)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt))
            + fmt + b"data" + struct.pack("<I", len(raw)) + raw)


# ------------------------------------------------------------------ 리샘플·길이
def resample(x, sr_in: int, sr_out: int = SR):
    """FFT 방식: 스펙트럼을 sr_out/2에서 자르거나(내릴 때, 위 주파수가 접혀 들어오지 않음) 0을 붙임(올릴 때)."""
    x = np.asarray(x, np.float64)
    if sr_in == sr_out or len(x) == 0:
        return x.copy()
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out < 1:
        return np.zeros(0)
    X = np.fft.rfft(x)
    m = n_out // 2 + 1
    Y = np.zeros(m, complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    if n_out % 2 == 0 and k == m:          # 새 나이퀴스트 칸은 실수로
        Y[m - 1] = Y[m - 1].real
    return np.fft.irfft(Y, n_out) * (n_out / len(x))


def fit(x, n: int):
    """길이 n으로 맞추기. 짧으면 가운데에 두고 양옆을 0으로. 길면 소리 에너지가 가장 큰 n칸: 에너지가 최대의 99% 이상인
    시작 위치가 이어진 구간(최대를 포함)의 가운데를 고름 → 조용한 데 둘러싸인 짧은 소리는 창 가운데에 옴.
    화면(audio.js DLAudio.fit)도 같은 규칙 (시험으로 맞춤)."""
    x = np.asarray(x, np.float64)
    if len(x) <= n:
        out = np.zeros(n)
        s = (n - len(x)) // 2
        out[s:s + len(x)] = x
        return out
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    e = c[n:] - c[:-n]
    k = int(np.argmax(e))
    ok = e >= 0.99 * e[k]
    lo, hi = k, k
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(e) - 1 and ok[hi + 1]:
        hi += 1
    s = (lo + hi) // 2
    return x[s:s + n].copy()


def n_samples(seconds: float) -> int:
    return int(round(SR * float(seconds)))


def n_frames(seconds: float) -> int:
    return int(round(FRAMES_PER_SECOND * float(seconds)))


def prepare(wave, sr: int, seconds: float = 1.0) -> np.ndarray:
    """파형(float [-1, 1] 또는 int16, 2차원이면 (칸, 채널)) → 직류 빼기 → 8 kHz → 길이 맞춤 (float64, SR·seconds칸)."""
    x = np.asarray(wave)
    if x.dtype.kind in "iu":
        x = x.astype(np.float64) / 32768.0
    x = np.asarray(x, np.float64)
    if x.ndim == 2:
        x = x.mean(1)
    x = x - x.mean() if len(x) else x
    return fit(resample(x, int(sr), SR), n_samples(seconds))


# ------------------------------------------------------------------ 멜 스펙트로그램
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, np.float64) / 700.0)   # HTK식


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, np.float64) / 2595.0) - 1.0)


def mel_filters(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = FMIN, fmax=None):
    """(n_mels, n_fft//2+1) 삼각 필터, 꼭대기 1 (HTK식, 넓이 맞추지 않음)."""
    fmax = sr / 2 if fmax is None else fmax
    f = np.arange(n_fft // 2 + 1) * sr / n_fft
    pts = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    up = (f[None] - lo) / (mid - lo)
    down = (hi - f[None]) / (hi - mid)
    return np.maximum(0.0, np.minimum(up, down))


def hann(n: int):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)          # 주기형(periodic)


def stft_power(x, n_fft: int = N_FFT, frames: int = FRAMES_PER_SECOND):
    """x (…, n) → (…, n_fft//2+1, frames). 프레임 k의 가운데 = hop·k + hop/2 (n을 frames칸으로 고르게), 양끝은 0으로 채워 자름."""
    x = np.asarray(x, np.float64)
    n = x.shape[-1]
    hop = n / frames
    centers = np.floor(hop * np.arange(frames) + hop / 2).astype(np.intp)
    pad = np.zeros(x.shape[:-1] + (n_fft,))
    xp = np.concatenate([pad, x, pad], -1)
    idx = centers[:, None] - n_fft // 2 + n_fft + np.arange(n_fft)[None]
    w = hann(n_fft)
    spec = np.fft.rfft(xp[..., idx] * w, axis=-1)
    return np.swapaxes(np.abs(spec) ** 2 / (w.sum() ** 2 / 4), -1, -2)    # 전체 크기 사인 ≈ 1 (0 dB)


_MEL = {}


def log_mel_fitted(x, frames=None):
    """길이를 맞춘 8 kHz 파형 (…, n) → (…, N_MELS, frames) float32 dB, 값 범위 [-TOP_DB, 0].
    바닥은 클립 최대에서 TOP_DB 아래 (0으로 채운 칸은 늘 -TOP_DB). 소리가 전혀 없는 클립은 전부 -TOP_DB."""
    x = np.asarray(x, np.float64)
    frames = int(frames or round(x.shape[-1] / (SR / FRAMES_PER_SECOND)))
    if "f" not in _MEL:
        _MEL["f"] = mel_filters()
    m = _MEL["f"] @ stft_power(x, N_FFT, frames)
    top = np.maximum(m.max(axis=(-2, -1), keepdims=True), AMIN)
    return (10.0 * np.log10(np.maximum(m, top * 10.0 ** (-TOP_DB / 10.0)) / top)).astype(np.float32)


def log_mel(wave, sr: int, seconds: float = 1.0) -> np.ndarray:
    """파형 하나 → (N_MELS, 시간 칸) dB. prepare + log_mel_fitted."""
    return log_mel_fitted(prepare(wave, sr, seconds), n_frames(seconds))


def features(clips: np.ndarray, seconds: float) -> np.ndarray:
    """길이를 맞춘 토막들 (n, SR·seconds) → 모델 입력 (n, N_MELS·시간 칸): 멜 칸(채널)이 먼저 펼친 dB 값."""
    F = n_frames(seconds)
    out = np.empty((len(clips), N_MELS * F), np.float32)
    for i in range(0, len(clips), CHUNK):
        part = np.asarray(clips[i:i + CHUNK], np.float64)
        out[i:i + len(part)] = log_mel_fitted(part, F).reshape(len(part), -1)
    return out


def to_int16(x) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, np.float64) * 32768), -32768, 32767).astype(np.int16)


def envelope(pcm, points: int = ENV_POINTS) -> list:
    """파형 → 화면의 위아래 대칭 봉우리 points개 (구간마다 |값|의 최대, 전체 크기 = 1)."""
    x = np.abs(np.asarray(pcm, np.float64))
    if np.asarray(pcm).dtype.kind in "iu":
        x = x / 32768.0
    if not len(x):
        return [0.0] * points
    edges = np.floor(np.arange(points) * len(x) / points).astype(np.intp)     # 웹(Pyodide)은 32비트: reduceat은 intp만
    if len(x) >= points:
        env = np.maximum.reduceat(x, edges)
    else:
        env = x[np.minimum(edges, len(x) - 1)]
    return np.round(env, 4).tolist()


def b64(pcm) -> str:
    """int16 PCM → base64 (리틀엔디언). 화면이 DLAudio.fromB64로 읽음."""
    return base64.b64encode(np.asarray(pcm, dtype="<i2").tobytes()).decode("ascii")


def from_b64(s: str) -> np.ndarray:
    raw = base64.b64decode(str(s or ""))
    return np.frombuffer(raw[:len(raw) - len(raw) % 2], dtype="<i2").astype(np.int16)


def check_seconds(seconds) -> float:
    from blocklearning.data import DataError, Issue
    try:
        s = float(seconds if seconds not in (None, "") else 1.0)
    except (TypeError, ValueError):
        s = -1.0
    if s not in SECONDS:
        raise DataError([Issue(None, None, f"길이 {seconds}초는 쓸 수 없음", f"{', '.join(f'{v:g}' for v in SECONDS)}초 중에서 고르세요")])
    return s


def meta(seconds: float, fitted: int = 0, skipped: Optional[list] = None, non_wav: Optional[dict] = None) -> dict:
    """화면·코드 내보내기가 쓰는 소리 정보 (summary.audio)."""
    skipped, non_wav = list(skipped or []), dict(non_wav or {})
    return {"rate": SR, "seconds": float(seconds), "n_mels": N_MELS, "frames": n_frames(seconds), "fmin": FMIN, "fmax": SR / 2,
            "n_fft": N_FFT, "top_db": TOP_DB, "fitted": int(fitted), "skipped": len(skipped), "skipped_names": skipped[:5],
            "non_wav": int(sum(non_wav.values())), "non_wav_exts": sorted(non_wav)}


# ------------------------------------------------------------------ 데이터 준비 (소리 작업의 카드·크게 보기)
QUIET_DB, QUIET_NOISE, QUIET_HEAD = 30.0, 10.0, 20.0   # 조용한 칸의 기준 (audio.js의 '조용한 곳에서 나누기'와 같음, quiet_thr)
THUMB_MELS, THUMB_FRAMES = 16, 32     # 카드 썸네일 스펙트로그램 (멜 32칸을 둘씩 평균 × 시간 32칸)
VIEW_MAX_FRAMES = 320     # 크게 보기 스펙트로그램의 시간 칸 상한 (10초)


def quiet_thr(e) -> float:
    """10 ms 칸 dB들 → 소리 기준: max(95번째 백분위 − 30, min(10번째 백분위 + 10, 99번째 백분위 − 20)) (audio.js quietThr)."""
    p10, p95, p99 = np.percentile(e, [10, 95, 99])
    return float(max(p95 - QUIET_DB, min(p10 + QUIET_NOISE, p99 - QUIET_HEAD)))


def clip_stats(x) -> dict:
    """8 kHz 파형 → 요약값: 길이(초)·가장 큰 소리(dBFS)·평균 소리 크기(dBFS, RMS)·조용한 칸의 비율."""
    x = np.asarray(x, np.float64)
    db = lambda v: round(float(20 * np.log10(v)), 2) if v > 0 else -120.0
    f = SR // 100
    m = len(x) // f
    quiet = 0.0
    if m:
        e = 10 * np.log10(np.mean(x[:m * f].reshape(m, f) ** 2, 1) + 1e-12)
        quiet = float(np.mean(e <= quiet_thr(e)))
    return {"seconds": round(len(x) / SR, 3), "peak_db": db(float(np.abs(x).max()) if len(x) else 0.0),
            "rms_db": db(float(np.sqrt(np.mean(x * x))) if len(x) else 0.0), "quiet": round(quiet, 3)}


def thumb(x) -> list:
    """카드 썸네일: 로그 멜 (THUMB_MELS × THUMB_FRAMES) dB 정수, 멜 칸이 먼저 (멜 0 = 가장 낮은 소리)."""
    m = log_mel_fitted(np.asarray(x, np.float64), THUMB_FRAMES)
    return np.round(m.reshape(THUMB_MELS, N_MELS // THUMB_MELS, THUMB_FRAMES).mean(1)).astype(int).ravel().tolist()


def view(x) -> dict:
    """크게 보기: 파형 봉우리 + 로그 멜 (N_MELS × 시간 칸, 1초에 32칸·최대 VIEW_MAX_FRAMES칸) + 눈금 정보."""
    x = np.asarray(x, np.float64)
    F = int(min(VIEW_MAX_FRAMES, max(16, round(len(x) / (SR / FRAMES_PER_SECOND)))))
    m = log_mel_fitted(x, F)
    return {"audio": True, "env": envelope(x), "spec": np.round(m, 1).ravel().tolist(), "spec_shape": [N_MELS, F],
            "seconds": round(len(x) / SR, 3), "rate": SR, "fmin": FMIN, "fmax": SR / 2}


def read_clip(path) -> np.ndarray:
    """데이터 준비의 토막 wav → 8 kHz float (다른 표본화율이면 바꿈)."""
    x, sr = read_wav(path)
    return resample(x, sr, SR) if sr != SR else x


# ------------------------------------------------------------------ 폴더·토막 읽기
def _err(message: str, hint: str):
    from blocklearning.data import DataError, Issue
    return DataError([Issue(None, None, message, hint)])


def _junk(name: str) -> bool:
    return name.startswith(".") or name == "__MACOSX" or name.lower() in JUNK


def audio_files(path: str) -> tuple:
    """폴더(맨 위 + 하위 폴더 한 단계) → ([(이름 '폴더/파일' 또는 '파일', 경로, 하위 폴더 이름 또는 None)], wav가 아닌 파일 {확장자: 수})."""
    root = Path(path)
    if not root.is_dir():
        raise _err(f"폴더를 찾을 수 없음: {path}", "클래스마다 하위 폴더에 wav가 든 폴더의 전체 경로를 넣으세요")
    files, other = [], {}

    def take(f: Path, name: str, sub):
        if not f.is_file() or _junk(f.name):
            return
        ext = f.suffix.lower()
        if ext == WAV_EXT:
            files.append((name, f, sub))
        else:
            other[ext.lstrip(".") or "?"] = other.get(ext.lstrip(".") or "?", 0) + 1

    entries = sorted(root.iterdir(), key=lambda e: e.name)
    for f in entries:
        take(f, f.name, None)
    for d in (e for e in entries if e.is_dir() and not _junk(e.name)):
        for f in sorted(d.iterdir(), key=lambda e: e.name):
            take(f, f"{d.name}/{f.name}", d.name)
    return files, other


def read_files(files: list, seconds: float) -> tuple:
    """[(이름, 경로, …)] → (읽은 이름, 길이를 맞춘 토막 (n, SR·seconds) float64, 길이를 맞춘 파일 수, 못 읽은 이름)."""
    n = n_samples(seconds)
    names, clips, fitted, skipped = [], [], 0, []
    for item in files:
        name, f = item[0], item[1]
        try:
            x, sr = read_wav(f)
            x = x - x.mean() if len(x) else x
            x = resample(x, sr, SR)
        except (OSError, ValueError, struct.error, MemoryError):
            skipped.append(name)
            continue
        fitted += len(x) != n
        names.append(name)
        clips.append(fit(x, n))
    return names, (np.stack(clips) if clips else np.zeros((0, n))), fitted, skipped


def _check_memory(count: int, seconds: float) -> None:
    need = count * (N_MELS * n_frames(seconds) * 8 + n_samples(seconds) * 2)
    if need > MAX_BYTES:
        raise _err("소리가 너무 많거나 깁니다", "길이를 줄이거나 파일 수를 줄이세요")


def load_audio_folder(path: str, seconds: float = 1.0, normalize: bool = True, test_ratio: float = 0.2, seed: int = 0):
    """소리 폴더 (폴더/클래스이름/*.wav) → 분류 Dataset. 입력은 로그 멜 (채널 N_MELS × 시간 칸), 듣기용 PCM도 함께."""
    seconds = check_seconds(seconds)
    files, other = audio_files(path)
    if not files:
        raise _err("wav 파일이 없습니다", "데이터 준비에서 mp3·m4a·ogg를 wav로 바꿔 쓰세요")
    classes = sorted({c for _, _, c in files if c is not None})
    if not classes:
        raise _err("클래스 하위 폴더가 없습니다", "소리/정상, 소리/고장처럼 나누거나 데이터 준비에서 정답을 붙이세요")
    if len(classes) < 2:
        raise _err("클래스가 하나뿐입니다", "분류에는 하위 폴더가 둘 이상 필요합니다")
    top = [f for f in files if f[2] is None]
    files = [f for f in files if f[2] is not None]          # 맨 위의 wav는 정답이 없어 쓰지 않음
    if len(files) > MAX_FILES:
        raise _err(f"wav가 {len(files):,}개 (한도 {MAX_FILES:,}개)", "파일 수를 줄이거나 나눠서 쓰세요")
    _check_memory(len(files), seconds)
    names, clips, fitted, skipped = read_files(files, seconds)
    if not names:
        raise _err("wav 파일을 하나도 읽지 못했습니다", "PCM·float wav인지 확인하세요 (데이터 준비에서 다시 저장하면 됩니다)")
    sub = {n: c for n, _, c in files}
    y = np.asarray([sub[n] for n in names], dtype=object)
    src = {"audio_folder": str(path), "seconds": seconds}
    if top:
        src["top_wav"] = len(top)
    return make_audio_dataset(features(clips, seconds), y, to_int16(clips), seconds, source=src, normalize=normalize,
                              test_ratio=test_ratio, seed=seed, fitted=fitted, skipped=skipped, non_wav=other)


def make_audio_dataset(X: np.ndarray, y, pcm: np.ndarray, seconds: float, classes: Optional[list] = None, source: Optional[dict] = None,
                       normalize: bool = True, test_ratio: float = 0.2, seed: int = 0, fitted: int = 0, skipped=None, non_wav=None):
    """로그 멜 특징 X (n, N_MELS·시간 칸) + 정답 + 듣기용 PCM (n, SR·seconds) int16 → 분류 Dataset (채널 N_MELS 시계열)."""
    from blocklearning.data import make_dataset
    return make_dataset(X, y, task="classification", normalize=normalize, test_ratio=test_ratio, seed=seed, classes=classes,
                        source=source, channels=N_MELS, audio=dict(meta(seconds, fitted, skipped, non_wav), pcm=pcm))


def example_clips(X, sr: int, seconds: float) -> np.ndarray:
    """예시 npz의 int16 파형들 → 길이를 맞춘 토막 (n, SR·seconds)."""
    return np.stack([prepare(x, sr, seconds) for x in np.asarray(X)]) if len(X) else np.zeros((0, n_samples(seconds)))


def read_clips(clips: list, seconds: float) -> tuple:
    """화면에서 녹음한 토막 [{name, rate, pcm(base64 int16)}] → (이름, 특징, PCM int16)."""
    if not isinstance(clips, list) or not clips:
        raise _err("녹음한 소리가 없음", "● 듣고 추론을 누르고 말하세요")
    names, out = [], []
    for i, c in enumerate(clips):
        c = c if isinstance(c, dict) else {}
        try:
            rate = int(c.get("rate") or 0)
        except (TypeError, ValueError):
            rate = 0
        if rate < 1000 or rate > 384000:
            raise _err("녹음의 표본화율이 맞지 않음", "다시 녹음하세요")
        x = from_b64(c.get("pcm"))
        names.append(str(c.get("name") or f"녹음 {i + 1}"))
        out.append(prepare(x, rate, seconds))
    clips_ = np.stack(out)
    return names, features(clips_, seconds), to_int16(clips_)


def read_predict_folder(path: str, seconds: float, classes: list) -> tuple:
    """⑤ 소리 폴더로 추론: 맨 위 + 하위 폴더 한 단계의 wav → (이름, 특징, PCM, 정답 또는 None).
    하위 폴더 이름이 모두 학습한 클래스 이름이면 그것을 정답으로 봄 (그림 폴더 추론과 같은 규칙)."""
    files, _ = audio_files(path)
    if not files:
        raise _err("wav 파일이 없습니다", "데이터 준비에서 mp3·m4a·ogg를 wav로 바꿔 쓰세요")
    if len(files) > MAX_FILES:
        raise _err(f"wav가 {len(files):,}개 (한도 {MAX_FILES:,}개)", "나눠서 추론하세요")
    _check_memory(len(files), seconds)
    names, clips, _, skipped = read_files(files, seconds)
    if not names:
        raise _err("wav 파일을 하나도 읽지 못했습니다", "PCM·float wav인지 확인하세요")
    sub = {n: c for n, _, c in files}
    labels = [sub[n] for n in names]
    known = set(map(str, classes))
    if not all(s is not None and s in known for s in labels):
        labels = None
    return names, features(clips, seconds), to_int16(clips), labels


# ------------------------------------------------------------------ 내보내는 코드 (codegen이 붙여 넣음: 위와 같은 함수)
CODE_FUNCS = ("read_wav", "resample", "fit", "hz_to_mel", "mel_to_hz", "mel_filters", "hann", "stft_power", "log_mel_fitted", "prepare")


def code_source(seconds: float) -> str:
    """내보내는 코드에 넣을 소리 전처리 (이 모듈의 함수 그대로 + wav_features·load_wav_folder)."""
    import inspect
    consts = (f"SR = {SR}\nN_FFT = {N_FFT}\nN_MELS = {N_MELS}\nFRAMES_PER_SECOND = {FRAMES_PER_SECOND}\nFMIN = {FMIN!r}\n"
              f"TOP_DB = {TOP_DB!r}\nAMIN = {AMIN!r}\nSECONDS = {float(seconds)!r}           # 학습한 소리 길이 (초)\n_MEL = {{}}\n")
    funcs = "\n\n".join(inspect.getsource(globals()[n]).rstrip() for n in CODE_FUNCS)
    extra = '''

def n_samples(seconds):
    return int(round(SR * float(seconds)))


def n_frames(seconds):
    return int(round(FRAMES_PER_SECOND * float(seconds)))


def wav_features(path, seconds=SECONDS):
    """wav 파일 하나 → 모델에 넣을 로그 멜 (N_MELS, 시간 칸) dB (BlockLearning과 같은 값)."""
    x, sr = read_wav(path)
    return log_mel_fitted(prepare(x, sr, seconds), n_frames(seconds))


def load_wav_folder(root, seconds=SECONDS):
    """폴더/클래스이름/*.wav → (X (샘플 수, N_MELS, 시간 칸), y 클래스 번호, 클래스 이름들)."""
    import os
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("."))
    X, y = [], []
    for k, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith(".wav"):
                X.append(wav_features(os.path.join(root, c, f), seconds))
                y.append(k)
    return np.stack(X), np.asarray(y), classes'''
    return "# ---- 소리 → 로그 멜 스펙트로그램 (BlockLearning blocklearning/audio.py와 같은 계산, numpy만)\n" + consts + "\n\n" + funcs + extra
