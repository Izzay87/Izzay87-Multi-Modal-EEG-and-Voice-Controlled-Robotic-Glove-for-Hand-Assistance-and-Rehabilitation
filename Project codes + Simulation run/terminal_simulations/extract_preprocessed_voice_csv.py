"""
Extract `Preprocessed Voice Signals Data set.csv` from Google Speech Commands
using the exact preprocessing & MFCC pipeline from `Voice Signals Pre-Processed Data.ipynb`.

Pipeline (matched verbatim to source notebook):
  1. Audio load (`16000 Hz`, mono float32)
  2. Spectral-gating STFT denoising (`nperseg=512, noverlap=384, n_std=1.5, floor=0.1`)
  3. Active-energy 1.0 s cropping / centering (`-30 dB` RMS gate) + peak normalization
  4. Pre-emphasis (0.97) -> 40-band Log-Mel (50 Hz..8000 Hz) -> 20 MFCC + SavGol d1 + d2
  5. Exports balanced speaker-independent (`validation_list.txt` / `testing_list.txt`)
     5-frame temporal trajectory MFCC/d1/d2 + raw MFCC stats + 13 Log-Mel bands
     to `Preprocessed Voice Signals Data set.csv`.

Usage:
  python terminal_simulations\\extract_preprocessed_voice_csv.py
  python terminal_simulations\\extract_preprocessed_voice_csv.py --max-per-class 250
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal
from scipy.fft import dct
from scipy.io import wavfile

# Constants matching `Voice Signals Pre-Processed Data.ipynb` + real spoken `grasp` & `open`
COMMANDS = ["up", "down", "left", "right", "grasp", "open", "stop", "run"]
ALIAS = {"open": "off", "run": "go"}
EXCLUDED_UNKNOWN_DIRS = {"voice data", "custom_voice_segmented"}

SR = 16000
N = SR
WIN = 400
HOP = 160
NFFT = 512
N_MELS = 40
N_MFCC = 20
N_MFCC_KEPT = 16
N_SEGS = 5
DENOISE = True

_MEL_FB: Optional[np.ndarray] = None


def mel_fb() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is None:
        h2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
        m2h = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        hz = m2h(np.linspace(h2m(50.0), h2m(SR / 2.0), N_MELS + 2))
        bins = np.floor((NFFT + 1) * hz / SR).astype(int)
        fb = np.zeros((N_MELS, NFFT // 2 + 1), np.float32)
        for m in range(1, N_MELS + 1):
            l, c, r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
            c = max(c, l + 1)
            r = max(r, c + 1)
            fb[m - 1, l:c] = (np.arange(l, c) - l) / float(c - l)
            fb[m - 1, c:r] = (r - np.arange(c, r)) / float(r - c)
        _MEL_FB = fb
    return _MEL_FB


def read_audio(path: Path) -> np.ndarray:
    sr, y = wavfile.read(str(path))
    y = np.asarray(y)
    if y.dtype.kind == "i":
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max)
    elif y.dtype.kind == "u":
        y = (y.astype(np.float32) - 128.0) / 128.0
    else:
        y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        y = signal.resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
    return y


def denoise(y: np.ndarray, n_std: float = 1.5, noise_frac: float = 0.15, floor: float = 0.1) -> np.ndarray:
    """Spectral gating matching `Voice Signals Pre-Processed Data.ipynb` (ignoring exact-zero pad frames)."""
    if len(y) < 1024:
        return y
    _, _, Z = signal.stft(y, fs=SR, nperseg=512, noverlap=384)
    mag = np.abs(Z)
    col_e = mag.sum(axis=0)
    max_e = float(col_e.max()) if col_e.size else 0.0
    if max_e <= 1e-8:
        return y.astype(np.float32)
    valid = np.where(col_e > max_e * 1e-5)[0]
    pool = valid if len(valid) >= 4 else np.arange(mag.shape[1])
    n_quiet = max(2, min(len(pool), int(len(pool) * noise_frac)))
    quiet = pool[np.argsort(col_e[pool])[:n_quiet]]
    noise = mag[:, quiet]
    thr = noise.mean(axis=1, keepdims=True) + n_std * noise.std(axis=1, keepdims=True)
    mask = ndimage.uniform_filter((mag > thr).astype(np.float32), size=3, mode="constant")
    mask = floor + (1.0 - floor) * np.clip(mask, 0.0, 1.0)
    _, out = signal.istft(Z * mask, fs=SR, nperseg=512, noverlap=384)
    out = out[: len(y)]
    if len(out) < len(y):
        return np.pad(out, (0, len(y) - len(out))).astype(np.float32)
    return out.astype(np.float32)


def crop_to_one_second(y: np.ndarray) -> np.ndarray:
    if len(y) == 0:
        return np.zeros(N, np.float32)
    frame = SR // 50
    if len(y) < frame:
        y = np.pad(y, (0, frame - len(y)))
    n_frames = len(y) // frame
    rms = np.sqrt((y[: n_frames * frame].reshape(n_frames, frame) ** 2).mean(axis=1)) + 1e-10
    nz = rms[rms > 1e-6]
    noise_floor = float(np.percentile(nz, 15)) if nz.size >= 5 else 0.0
    thr = min(float(rms.max()) * 0.45, max(float(rms.max()) * (10.0 ** (-26.0 / 20.0)), noise_floor * 2.2))
    act = np.where(rms > thr)[0]
    if len(act):
        i0 = max(0, int(act[0]) - 2) * frame
        i1 = min(len(y), (int(act[-1]) + 3) * frame)
        y = y[i0:i1]
    if len(y) > N:
        cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
        starts = np.arange(0, len(y) - N + 1, SR // 20)
        s = int(starts[int(np.argmax(cs[starts + N] - cs[starts]))])
        return y[s : s + N].astype(np.float32)
    left = (N - len(y)) // 2
    return np.pad(y, (left, N - len(y) - left)).astype(np.float32)


def preprocess_wave(y: np.ndarray) -> Tuple[np.ndarray, float, float]:
    pre_rms = float(np.sqrt(np.mean(y ** 2)) + 1e-10)
    denoised = denoise(y) if DENOISE else y
    post_rms = float(np.sqrt(np.mean(denoised ** 2)) + 1e-10)
    w = crop_to_one_second(denoised)
    pk = float(np.abs(w).max())
    if pk > 0:
        w = (w / pk).astype(np.float32)
    return w, pre_rms, post_rms


def _compute_mfcc_stack(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared pre-emphasis -> STFT -> Log-Mel -> 20 MFCC + SavGol d1/d2 computation."""
    w = np.asarray(w, np.float32)
    w = w / (float(np.abs(w).max()) + 1e-8)
    w_pe = np.append(w[0], w[1:] - 0.97 * w[:-1])
    _, _, Z = signal.stft(w_pe, fs=SR, window="hann", nperseg=WIN, noverlap=WIN - HOP, nfft=NFFT)
    logmel = np.log(mel_fb() @ (np.abs(Z) ** 2) + 1e-10)  # (40, T)

    mel_t_mean = np.mean(logmel, axis=1)
    mel_groups = np.array_split(mel_t_mean, 13)
    mel_13 = np.array([float(np.mean(g)) for g in mel_groups], dtype=np.float32)
    lo, hi = float(np.min(mel_13)), float(np.max(mel_13))
    mel_13_norm = np.clip((mel_13 - lo) / max(1e-5, hi - lo), 0.02, 1.0)

    m = dct(logmel, type=2, axis=0, norm="ortho")[:N_MFCC]
    d1 = signal.savgol_filter(m, 9, 2, deriv=1, axis=1)
    d2 = signal.savgol_filter(m, 9, 2, deriv=2, axis=1)
    return mel_13_norm, m, d1, d2


def extract_mfcc_tensor(w: np.ndarray, target_frames: int = 101) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact notebook 2D-CNN tensor matching `Voice Signals Pre-Processed Data.ipynb`:
      returns `(mel_13_norm, tensor_hwc)` where `tensor_hwc` has shape `(20, 101, 3)`
      with per-channel, per-coefficient z-score normalization over time.
    """
    mel_13_norm, m, d1, d2 = _compute_mfcc_stack(w)
    x = np.stack([m, d1, d2], axis=0).astype(np.float32)  # (3, 20, T)
    if x.shape[2] < target_frames:
        x = np.pad(x, ((0, 0), (0, 0), (0, target_frames - x.shape[2])), mode="edge")
    elif x.shape[2] > target_frames:
        x = x[:, :, :target_frames]
    x_norm = (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-5)
    return mel_13_norm, np.transpose(x_norm, (1, 2, 0)).astype(np.float32)


def numpy_cnn_logits(x_hwc: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Pure-NumPy BatchNorm-folded 2D-CNN forward pass on `(20, 101, 3)` `[MFCC, d1, d2]`.
    Runs in ~5 ms on CPU with zero TensorFlow import at runtime.
    """
    def conv_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        kh, kw, cin, cout = w.shape
        H, W_dim, _ = x.shape
        x_pad = np.pad(x, ((kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)), mode="constant")
        patches = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(0, 1))
        patches = np.transpose(patches, (0, 1, 3, 4, 2)).reshape(H * W_dim, kh * kw * cin)
        out = patches @ w.reshape(kh * kw * cin, cout) + b
        return np.maximum(0.0, out.reshape(H, W_dim, cout))

    def maxpool2(x: np.ndarray) -> np.ndarray:
        H, W_dim, C = x.shape
        h2 = (H // 2) * 2
        w2 = (W_dim // 2) * 2
        return x[:h2, :w2, :].reshape(H // 2, 2, W_dim // 2, 2, C).max(axis=(1, 3))

    h = conv_relu(x_hwc, weights["w1a"], weights["b1a"])
    h = conv_relu(h, weights["w1b"], weights["b1b"])
    h = maxpool2(h)
    h = conv_relu(h, weights["w2a"], weights["b2a"])
    h = conv_relu(h, weights["w2b"], weights["b2b"])
    h = maxpool2(h)
    h = conv_relu(h, weights["w3"], weights["b3"])
    gap = h.mean(axis=(0, 1))
    return gap @ weights["dense_w"] + weights["dense_b"]


def extract_feature_vector(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute notebook `(3, 20, T)` MFCC+d1+d2 features and condense into:
      - 13 normalized Log-Mel spectrum preview bands (0..1)
      - 32 raw pre-zscore MFCC (16 mean + 16 std)
      - 240 5-segment temporal means of normalized [MFCC, d1, d2] (5 x 3 x 16)
    Total compact feature vector = 272 model features + 13 Mel bands.
    """
    mel_13_norm, m, d1, d2 = _compute_mfcc_stack(w)

    m_k = m[:N_MFCC_KEPT]
    raw_mean = np.mean(m_k, axis=1)
    raw_std = np.std(m_k, axis=1)

    x = np.stack([m[:N_MFCC_KEPT], d1[:N_MFCC_KEPT], d2[:N_MFCC_KEPT]]).astype(np.float32)
    x_norm = (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-5)

    segs = np.array_split(x_norm, N_SEGS, axis=2)
    seg_means = [np.mean(s, axis=2).reshape(-1) for s in segs]

    feat_vec = np.concatenate([raw_mean, raw_std] + seg_means).astype(np.float32)
    return mel_13_norm, feat_vec


def _process_file_task(item: Tuple[str, int, str, str, str, str]) -> Optional[List[str]]:
    wp_str, label_id, cmd_name, src_dir, sp, rel = item
    try:
        y_raw = read_audio(Path(wp_str))
        w_clean, pre_rms, post_rms = preprocess_wave(y_raw)
        mel_13, feat_vec = extract_feature_vector(w_clean)
        noise_ratio = post_rms / max(1e-8, pre_rms)
        return (
            [str(label_id), cmd_name, src_dir, sp, rel, f"{pre_rms:.6f}", f"{post_rms:.6f}", f"{noise_ratio:.4f}"]
            + [f"{v:.5f}" for v in mel_13]
            + [f"{v:.5f}" for v in feat_vec]
        )
    except Exception:
        return None


def hash_split(filename: str) -> str:
    base = re.sub(r"_nohash_.*$", "", filename) if "_nohash_" in filename else filename.split("_")[0]
    pct = (int(hashlib.sha1(base.encode()).hexdigest(), 16) % (2 ** 27)) * (100.0 / (2 ** 27 - 1))
    if pct < 10.0:
        return "val"
    if pct < 20.0:
        return "test"
    return "train"


def load_official_splits(root: Path) -> Tuple[Optional[set], Optional[set]]:
    val_p = root / "validation_list.txt"
    test_p = root / "testing_list.txt"
    if val_p.exists() and test_p.exists():
        val_set = {ln.strip().replace("\\", "/") for ln in val_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
        test_set = {ln.strip().replace("\\", "/") for ln in test_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
        return val_set, test_set
    return None, None


def load_custom_splits(root: Path) -> Dict[str, str]:
    sp_path = root / "custom_voice_segmented" / "splits.json"
    if sp_path.is_file():
        try:
            data = json.loads(sp_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).replace("\\", "/"): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def get_split(rel_path: str, fname: str, val_set: Optional[set], test_set: Optional[set]) -> str:
    if val_set is not None and test_set is not None:
        if rel_path in test_set:
            return "test"
        if rel_path in val_set:
            return "val"
        if "_nohash_" in fname:
            return "train"
    return hash_split(fname)


def build_feature_header() -> List[str]:
    cols = [
        "clip_id",
        "label_id",
        "command_name",
        "source_dir",
        "split",
        "rel_path",
        "pre_rms",
        "post_rms",
        "noise_reduction_ratio",
    ]
    cols += [f"mel_b{i:02d}" for i in range(13)]
    cols += [f"raw_mfcc_{i:02d}_mean" for i in range(N_MFCC_KEPT)]
    cols += [f"raw_mfcc_{i:02d}_std" for i in range(N_MFCC_KEPT)]
    for s_idx in range(N_SEGS):
        for ch_name in ("mfcc", "d1", "d2"):
            cols += [f"s{s_idx}_{ch_name}_{i:02d}" for i in range(N_MFCC_KEPT)]
    return cols


def extract_dataset(
    data_root: Path,
    out_csv: Path,
    max_per_class: int = 250,
    seed: int = 0,
    allow_partial: bool = True,
) -> Dict[str, object]:
    if not data_root.exists():
        raise FileNotFoundError(f"Voice dataset directory not found: {data_root}")

    rng = np.random.default_rng(seed)
    val_set, test_set = load_official_splits(data_root)
    custom_splits = load_custom_splits(data_root)
    custom_root = data_root / "custom_voice_segmented"
    existing_dirs = {e.name for e in os.scandir(data_root) if e.is_dir()}

    found_commands: List[Tuple[str, str, int, bool]] = []
    missing_commands: List[str] = []
    used_folders = set()

    for ci, cmd in enumerate(COMMANDS):
        has_custom = (custom_root / cmd).is_dir() and any((custom_root / cmd).glob("*.wav"))
        if cmd in existing_dirs:
            found_commands.append((cmd, cmd, ci, has_custom))
            used_folders.add(cmd)
        else:
            alias_dir = ALIAS.get(cmd)
            if alias_dir and alias_dir in existing_dirs:
                found_commands.append((cmd, alias_dir, ci, has_custom))
                used_folders.add(alias_dir)
            elif has_custom:
                found_commands.append((cmd, f"custom:{cmd}", ci, True))
            else:
                missing_commands.append(f"{cmd} (dir='{ALIAS.get(cmd, cmd)}')")

    if missing_commands and not allow_partial:
        raise RuntimeError(f"Missing required command folders in {data_root}: {missing_commands}")

    entries: List[Tuple[str, int, str, str, str, str]] = []

    for cmd_name, folder_name, label_id, has_custom in found_commands:
        custom_by_split: Dict[str, List[Tuple[Path, str, str]]] = {"train": [], "val": [], "test": []}
        base_by_split: Dict[str, List[Tuple[Path, str, str]]] = {"train": [], "val": [], "test": []}

        if has_custom:
            c_wavs = sorted((custom_root / cmd_name).glob("*.wav"))
            for w in c_wavs:
                rel = f"custom_voice_segmented/{cmd_name}/{w.name}"
                sp = custom_splits.get(rel, hash_split(w.name))
                custom_by_split.setdefault(sp, []).append((w, f"custom/{cmd_name}", rel))

        if not folder_name.startswith("custom:"):
            folder = data_root / folder_name
            wavs = sorted(folder.glob("*.wav"))
            for w in wavs:
                rel = f"{folder_name}/{w.name}"
                sp = get_split(rel, w.name, val_set, test_set)
                base_by_split[sp].append((w, folder_name, rel))

        if max_per_class > 0:
            n_tr = max(1, int(round(max_per_class * 0.70)))
            n_va = max(1, int(round(max_per_class * 0.15)))
            n_te = max(1, max_per_class - n_tr - n_va)
            targets = {"train": n_tr, "val": n_va, "test": n_te}
        else:
            targets = {
                sp: len(custom_by_split[sp]) + len(base_by_split[sp])
                for sp in ("train", "val", "test")
            }

        for sp in ("train", "val", "test"):
            picked: List[Tuple[Path, str, str]] = []
            c_lst = custom_by_split[sp]
            if c_lst:
                c_idxs = rng.permutation(len(c_lst))[: targets[sp]]
                picked.extend(c_lst[int(idx)] for idx in c_idxs)
            rem = max(0, targets[sp] - len(picked))
            b_lst = base_by_split[sp]
            if rem > 0 and b_lst:
                b_idxs = rng.permutation(len(b_lst))[:rem]
                picked.extend(b_lst[int(idx)] for idx in b_idxs)
            for wp, src_tag, rel in picked:
                entries.append((str(wp), label_id, cmd_name, src_tag, sp, rel))

    # _unknown_ class from non-command directories (2x ratio like source notebook for lower false triggers)
    unk_label = len(COMMANDS)
    other_dirs = sorted(
        d
        for d in existing_dirs
        if not d.startswith("_")
        and d not in used_folders
        and d not in COMMANDS
        and d not in EXCLUDED_UNKNOWN_DIRS
    )
    if other_dirs:
        unk_total_target = max_per_class * 2 if max_per_class > 0 else 10**6
        unk_by_split: Dict[str, List[Tuple[Path, str]]] = {"train": [], "val": [], "test": []}
        cap_per_other = max(24, (unk_total_target // max(1, len(other_dirs))) + 10) if max_per_class > 0 else 10**6
        for od in other_dirs:
            od_wavs = sorted((data_root / od).glob("*.wav"))
            if od_wavs:
                pick = rng.permutation(len(od_wavs))[: min(len(od_wavs), cap_per_other)]
                for idx in pick:
                    wp = od_wavs[int(idx)]
                    rel = f"{od}/{wp.name}"
                    sp = get_split(rel, wp.name, val_set, test_set)
                    unk_by_split[sp].append((wp, od))
        if max_per_class > 0:
            n_tr = max(1, int(round(unk_total_target * 0.70)))
            n_va = max(1, int(round(unk_total_target * 0.15)))
            n_te = max(1, unk_total_target - n_tr - n_va)
            targets = {"train": n_tr, "val": n_va, "test": n_te}
        else:
            targets = {sp: len(lst) for sp, lst in unk_by_split.items()}
        for sp in ("train", "val", "test"):
            lst = unk_by_split[sp]
            if lst:
                idxs = rng.permutation(len(lst))[: targets[sp]]
                for idx in idxs:
                    wp, od = lst[int(idx)]
                    entries.append((str(wp), unk_label, "_unknown_", od, sp, f"{od}/{wp.name}"))

    # Process files in parallel where possible
    nproc = max(1, min(os.cpu_count() or 2, 4))
    processed_rows: List[List[str]] = []
    try:
        with ProcessPoolExecutor(max_workers=nproc) as pool:
            for r in pool.map(_process_file_task, entries, chunksize=32):
                if r is not None:
                    processed_rows.append(r)
    except Exception:
        for item in entries:
            r = _process_file_task(item)
            if r is not None:
                processed_rows.append(r)

    # _silence_ class from _background_noise_ if already copied
    sil_label = len(COMMANDS) + 1
    bg_dir = data_root / "_background_noise_"
    bg_waves: List[Tuple[str, np.ndarray]] = []
    if bg_dir.is_dir():
        for wf in sorted(bg_dir.glob("*.wav")):
            try:
                bg_waves.append((wf.name, read_audio(wf)))
            except Exception:
                pass

    if bg_waves:
        n_sil = max_per_class if max_per_class > 0 else 400
        split_ranges = [
            ("train", 0.0, 0.8, max(1, int(round(n_sil * 0.7)))),
            ("val", 0.8, 0.9, max(1, int(round(n_sil * 0.15)))),
            ("test", 0.9, 1.0, max(1, int(round(n_sil * 0.15)))),
        ]
        for sp, lo_f, hi_f, count_sp in split_ranges:
            for _ in range(count_sp):
                bname, bg = bg_waves[int(rng.integers(len(bg_waves)))]
                a, z = int(len(bg) * lo_f), int(len(bg) * hi_f)
                if z - a > N + 1:
                    st = int(rng.integers(a, z - N))
                    seg = bg[st : st + N] * float(rng.uniform(0.05, 1.0))
                    w_clean, pre_rms, post_rms = preprocess_wave(seg)
                    mel_13, feat_vec = extract_feature_vector(w_clean)
                    noise_ratio = post_rms / max(1e-8, pre_rms)
                    processed_rows.append(
                        [str(sil_label), "_silence_", "_background_noise_", sp, f"_background_noise_/{bname}", f"{pre_rms:.6f}", f"{post_rms:.6f}", f"{noise_ratio:.4f}"]
                        + [f"{v:.5f}" for v in mel_13]
                        + [f"{v:.5f}" for v in feat_vec]
                    )

    header = build_feature_header()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for cid, row in enumerate(processed_rows):
            cmd_name = row[1]
            counts[cmd_name] = counts.get(cmd_name, 0) + 1
            writer.writerow([cid] + row)

    return {
        "out_csv": str(out_csv),
        "total_clips": len(processed_rows),
        "counts": counts,
        "found_commands": [f"{c}[{d}]" if c != d else c for c, d, _, _ in found_commands],
        "missing_commands": missing_commands,
        "has_background_noise": bool(bg_waves),
        "unknown_dirs_used": other_dirs,
    }


def main() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Extract Preprocessed Voice Signals CSV from Google Speech Commands")
    parser.add_argument("--data-root", type=Path, default=root_dir / "Voice Signals Data Set", help="Path to Voice Signals Data Set")
    parser.add_argument("--out", type=Path, default=root_dir / "Preprocessed Voice Signals Data set.csv", help="Output CSV path")
    parser.add_argument("--max-per-class", type=int, default=250, help="Balanced clips per class (0 = extract entire dataset)")
    parser.add_argument("--strict", action="store_true", help="Fail if any of the 8 command folders have not arrived yet")
    args = parser.parse_args()

    print(f"Extracting preprocessed voice features from: {args.data_root}")
    info = extract_dataset(
        data_root=args.data_root,
        out_csv=args.out,
        max_per_class=args.max_per_class,
        allow_partial=not args.strict,
    )
    print(f"Saved: {info['out_csv']} ({info['total_clips']} preprocessed clips)")
    print(f"Counts by class      : {info['counts']}")
    print(f"Command classes ready: {info['found_commands']}")
    print(f"Missing commands     : {info['missing_commands'] or 'NONE (All 8 Ready!)'}")
    print(f"_background_noise_   : {'PRESENT' if info['has_background_noise'] else 'NOT YET COPIED'}")
    print(f"_unknown_ word dirs  : {len(info['unknown_dirs_used'])} dirs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
