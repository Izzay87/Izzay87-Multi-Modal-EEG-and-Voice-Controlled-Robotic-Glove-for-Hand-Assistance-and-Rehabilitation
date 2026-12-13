"""
Train & export a compact, noise- and microphone-robust 2D-CNN keyword spotter
matching `Voice Signals Pre-Processed Data.ipynb` (`(20, 101, 3)` `[MFCC, d1, d2]`).

Exports BatchNorm-folded weights to `terminal_simulations/voice_cnn_weights.npz`
so `02_voice_terminal_sim.py` and `03_multimodal_terminal_sim.py` run inference in
pure NumPy (<6 ms per utterance, ZERO TensorFlow import on simulator startup).
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

_mpl_dir = os.path.join(tempfile.gettempdir(), "fyp_mpl_cache")
os.makedirs(_mpl_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_dir)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from scipy import signal
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_preprocessed_voice_csv import (  # noqa: E402
    ALIAS,
    COMMANDS,
    EXCLUDED_UNKNOWN_DIRS,
    N,
    SR,
    extract_mfcc_tensor,
    get_split,
    load_custom_splits,
    load_official_splits,
    numpy_cnn_logits,
    preprocess_wave,
    read_audio,
)

ALL_LABELS = tuple(COMMANDS) + ("_unknown_", "_silence_")
_SOS_HP85 = signal.butter(4, 85.0, btype="highpass", fs=SR, output="sos")
_SOS_LP36 = signal.butter(4, 3600.0, btype="lowpass", fs=SR, output="sos")
_BG_TRAIN_SEGMENTS: List[np.ndarray] = []


def _init_worker(bg_list: List[np.ndarray]) -> None:
    global _BG_TRAIN_SEGMENTS
    _BG_TRAIN_SEGMENTS = bg_list


def _augment_mic_wave(w_1s: np.ndarray, r: np.random.Generator, add_extra_padding: bool = True) -> np.ndarray:
    """Simulate real laptop/Bluetooth headset capture variations before re-preprocessing."""
    y = w_1s.astype(np.float32).copy()
    # Speed/pitch perturbation (0.90x .. 1.10x) for cross-speaker generalization
    if r.random() < 0.60:
        rate = float(r.uniform(0.90, 1.10))
        n_rs = max(int(0.4 * SR), int(round(len(y) / rate)))
        y_rs = signal.resample(y, n_rs).astype(np.float32)
        if len(y_rs) >= len(y):
            st_r = (len(y_rs) - len(y)) // 2
            y = y_rs[st_r : st_r + len(y)]
        else:
            pad_l = (len(y) - len(y_rs)) // 2
            y = np.pad(y_rs, (pad_l, len(y) - len(y_rs) - pad_l)).astype(np.float32)
    # Time shift up to +/- 110 ms
    y = np.roll(y, int(r.integers(-int(0.11 * SR), int(0.11 * SR) + 1)))
    # Random loudness & subtle mic response curve
    y = y * float(r.uniform(0.35, 1.35))
    if r.random() < 0.65:
        y = signal.sosfilt(_SOS_HP85, y).astype(np.float32)
    if r.random() < 0.30:
        # Simulate bandwidth-limited Bluetooth HFP voice profile (~3.6 kHz)
        y = signal.sosfilt(_SOS_LP36, y).astype(np.float32)
    if add_extra_padding and r.random() < 0.55:
        # Wrap with live-mic-like ambient pre-roll & trailing capture lengths (total > 1.0 s)
        pre = np.zeros(int(r.integers(1280, 4800)), dtype=np.float32)
        post = np.zeros(int(r.integers(1280, 5600)), dtype=np.float32)
        y = np.concatenate([pre, y, post])

    # Add real ambient noise or colored room noise at realistic SNR (4..28 dB)
    sig_std = float(np.std(w_1s)) + 1e-6
    snr_db = float(r.uniform(5.0, 28.0))
    noise_rms = sig_std / (10.0 ** (snr_db / 20.0))
    if _BG_TRAIN_SEGMENTS and r.random() < 0.78:
        bg = _BG_TRAIN_SEGMENTS[int(r.integers(len(_BG_TRAIN_SEGMENTS)))]
        if len(bg) > len(y) + 1:
            st = int(r.integers(0, len(bg) - len(y)))
            seg = bg[st : st + len(y)].astype(np.float32)
        else:
            rep = int(math.ceil(len(y) / max(1, len(bg))))
            seg = np.tile(bg, rep)[: len(y)].astype(np.float32)
        seg = seg / (float(np.std(seg)) + 1e-6)
        y = y + seg * noise_rms
    elif r.random() < 0.70:
        wh = r.normal(0.0, 1.0, len(y)).astype(np.float32)
        y = y + wh * noise_rms

    return y.astype(np.float32)


def _process_item(task: Tuple[str, object, int, str, int, int]) -> List[Tuple[np.ndarray, int, str]]:
    kind, payload, label_idx, split_name, n_aug, seed = task
    r = np.random.default_rng(seed)
    try:
        if kind == "file":
            y_raw = read_audio(Path(str(payload)))
        else:
            bg_arr, st, gain = payload  # type: ignore[misc]
            y_raw = (bg_arr[st : st + N] * gain).astype(np.float32)
            if len(y_raw) < N:
                y_raw = np.pad(y_raw, (0, N - len(y_raw)))

        results: List[Tuple[np.ndarray, int, str]] = []
        w_clean, _, _ = preprocess_wave(y_raw)
        _, tens_clean = extract_mfcc_tensor(w_clean)
        results.append((tens_clean, label_idx, split_name))

        if split_name == "train" and n_aug > 0:
            for _ in range(n_aug):
                if label_idx == ALL_LABELS.index("_silence_"):
                    # Keep _silence_ pure noise variants (HPF / level / bg only)
                    aug_w = y_raw.copy()
                    if r.random() < 0.65:
                        aug_w = signal.sosfilt(_SOS_HP85, aug_w).astype(np.float32)
                    aug_w = aug_w + r.normal(0.0, 0.015, len(aug_w)).astype(np.float32)
                else:
                    aug_w = _augment_mic_wave(w_clean, r)
                w_aug, _, _ = preprocess_wave(aug_w)
                _, tens_aug = extract_mfcc_tensor(w_aug)
                results.append((tens_aug, label_idx, split_name))
        return results
    except Exception:
        return []


def collect_tasks(data_root: Path, max_per_cmd: int = 850, n_aug: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    val_set, test_set = load_official_splits(data_root)
    custom_splits = load_custom_splits(data_root)
    custom_root = data_root / "custom_voice_segmented"
    existing_dirs = {e.name for e in os.scandir(data_root) if e.is_dir()}

    bg_full: List[np.ndarray] = []
    bg_dir = data_root / "_background_noise_"
    if bg_dir.is_dir():
        for wf in sorted(bg_dir.glob("*.wav")):
            try:
                bg_full.append(read_audio(wf))
            except Exception:
                pass
    if not bg_full:
        bg_full = [np.random.default_rng(i).normal(0.0, 0.1, SR * 25).astype(np.float32) for i in range(3)]
    bg_train = [b[: int(len(b) * 0.80)] for b in bg_full]

    used_folders = set()
    tasks: List[Tuple[str, object, int, str, int, int]] = []
    counts_split: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    n_tr = int(round(max_per_cmd * 0.72))
    n_va = int(round(max_per_cmd * 0.14))
    n_te = max_per_cmd - n_tr - n_va

    for ci, cmd in enumerate(COMMANDS):
        custom_by_sp: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
        c_dir = custom_root / cmd
        if c_dir.is_dir():
            for w in sorted(c_dir.glob("*.wav")):
                rel_c = f"custom_voice_segmented/{cmd}/{w.name}"
                sp_c = custom_splits.get(rel_c, "train")
                custom_by_sp.setdefault(sp_c, []).append(w)

        c_aug = 14 if cmd == "grasp" else 4
        for sp in ("train", "val", "test"):
            for w in custom_by_sp[sp]:
                tasks.append(("file", str(w), ci, sp, c_aug, int(rng.integers(1 << 30))))
                counts_split[sp] += 1

        folder_name = cmd if (cmd in existing_dirs) else ALIAS.get(cmd)
        if folder_name and folder_name in existing_dirs:
            used_folders.add(folder_name)
            wavs = sorted((data_root / folder_name).glob("*.wav"))
            by_sp: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
            for w in wavs:
                sp = get_split(f"{folder_name}/{w.name}", w.name, val_set, test_set)
                by_sp[sp].append(w)

            for sp, cap in (("train", n_tr), ("val", n_va), ("test", n_te)):
                rem_cap = max(0, cap - len(custom_by_sp[sp]))
                lst = by_sp[sp]
                if lst and rem_cap > 0:
                    idxs = rng.permutation(len(lst))[:rem_cap]
                    for idx in idxs:
                        tasks.append(("file", str(lst[int(idx)]), ci, sp, n_aug, int(rng.integers(1 << 30))))
                        counts_split[sp] += 1

    # Balanced _unknown_ (1.5x per command)
    unk_idx = ALL_LABELS.index("_unknown_")
    other_dirs = sorted(
        d
        for d in existing_dirs
        if not d.startswith("_")
        and d not in used_folders
        and d not in COMMANDS
        and d not in EXCLUDED_UNKNOWN_DIRS
    )
    unk_by_sp: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    for od in other_dirs:
        od_wavs = sorted((data_root / od).glob("*.wav"))
        if od_wavs:
            pick = rng.permutation(len(od_wavs))[: max(30, (max_per_cmd * 2) // max(1, len(other_dirs)) + 20)]
            for idx in pick:
                w = od_wavs[int(idx)]
                sp = get_split(f"{od}/{w.name}", w.name, val_set, test_set)
                unk_by_sp[sp].append(w)

    unk_total = int(round(max_per_cmd * 1.5))
    for sp, cap in (("train", int(unk_total * 0.72)), ("val", int(unk_total * 0.14)), ("test", int(unk_total * 0.14))):
        lst = unk_by_sp[sp]
        if lst:
            idxs = rng.permutation(len(lst))[:cap]
            for idx in idxs:
                tasks.append(("file", str(lst[int(idx)]), unk_idx, sp, n_aug, int(rng.integers(1 << 30))))
                counts_split[sp] += 1

    # Balanced _silence_ (0.9x per command, time-ordered splits to prevent leakage)
    sil_idx = ALL_LABELS.index("_silence_")
    sil_total = int(round(max_per_cmd * 0.9))
    for sp, lo_f, hi_f, cap in (
        ("train", 0.0, 0.80, int(sil_total * 0.72)),
        ("val", 0.80, 0.90, int(sil_total * 0.14)),
        ("test", 0.90, 1.00, int(sil_total * 0.14)),
    ):
        for _ in range(cap):
            bg = bg_full[int(rng.integers(len(bg_full)))]
            a, z = int(len(bg) * lo_f), int(len(bg) * hi_f)
            if z - a > N + 1:
                st = int(rng.integers(a, z - N))
                gain = float(rng.uniform(0.05, 1.0))
                tasks.append(("bg", (bg, st, gain), sil_idx, sp, 1, int(rng.integers(1 << 30))))
                counts_split[sp] += 1

    return tasks, bg_train, counts_split


def fold_conv_bn(conv_layer, bn_layer) -> Tuple[np.ndarray, np.ndarray]:
    """Fold Conv2D kernel + BatchNormalization into a single affine `(W_folded, b_folded)`."""
    W = conv_layer.get_weights()[0].astype(np.float32)  # (kh, kw, cin, cout)
    gamma, beta, mean, var = [w.astype(np.float32) for w in bn_layer.get_weights()]
    eps = float(bn_layer.epsilon)
    scale = gamma / np.sqrt(var + eps)
    W_folded = W * scale.reshape((1, 1, 1, -1))
    b_folded = beta - mean * scale
    return W_folded, b_folded


def main() -> int:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    data_root = root / "Voice Signals Data Set"
    out_npz = Path(__file__).resolve().parent / "voice_cnn_weights.npz"

    print(f"Collecting Speech Commands + custom WAV tasks from: {data_root}", flush=True)
    tasks, bg_train, counts = collect_tasks(data_root, max_per_cmd=850, n_aug=2, seed=42)
    print(f"Tasks scheduled: {counts} (total raw files={len(tasks)})", flush=True)

    X_tr_list: List[np.ndarray] = []
    y_tr_list: List[int] = []
    X_va_list: List[np.ndarray] = []
    y_va_list: List[int] = []
    X_te_list: List[np.ndarray] = []
    y_te_list: List[int] = []

    nproc = max(1, min(os.cpu_count() or 2, 4))
    with ProcessPoolExecutor(max_workers=nproc, initializer=_init_worker, initargs=(bg_train,)) as pool:
        for batch_res in pool.map(_process_item, tasks, chunksize=32):
            for tens, lbl, sp in batch_res:
                if sp == "train":
                    X_tr_list.append(tens)
                    y_tr_list.append(lbl)
                elif sp == "val":
                    X_va_list.append(tens)
                    y_va_list.append(lbl)
                else:
                    X_te_list.append(tens)
                    y_te_list.append(lbl)

    X_tr = np.stack(X_tr_list).astype(np.float32)
    y_tr = np.array(y_tr_list, dtype=np.int32)
    X_va = np.stack(X_va_list).astype(np.float32)
    y_va = np.array(y_va_list, dtype=np.int32)
    X_te = np.stack(X_te_list).astype(np.float32)
    y_te = np.array(y_te_list, dtype=np.int32)
    print(f"Extracted tensors in {time.perf_counter() - t0:.1f}s -> Train={X_tr.shape}, Val={X_va.shape}, Test={X_te.shape}", flush=True)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)

    inp = tf.keras.layers.Input(shape=(20, 101, 3))
    c1a = tf.keras.layers.Conv2D(20, 3, padding="same", use_bias=False, name="c1a")(inp)
    b1a = tf.keras.layers.BatchNormalization(name="b1a")(c1a)
    x = tf.keras.layers.ReLU()(b1a)
    c1b = tf.keras.layers.Conv2D(20, 3, padding="same", use_bias=False, name="c1b")(x)
    b1b = tf.keras.layers.BatchNormalization(name="b1b")(c1b)
    x = tf.keras.layers.ReLU()(b1b)
    x = tf.keras.layers.MaxPool2D(2)(x)

    c2a = tf.keras.layers.Conv2D(36, 3, padding="same", use_bias=False, name="c2a")(x)
    b2a = tf.keras.layers.BatchNormalization(name="b2a")(c2a)
    x = tf.keras.layers.ReLU()(b2a)
    c2b = tf.keras.layers.Conv2D(36, 3, padding="same", use_bias=False, name="c2b")(x)
    b2b = tf.keras.layers.BatchNormalization(name="b2b")(c2b)
    x = tf.keras.layers.ReLU()(b2b)
    x = tf.keras.layers.MaxPool2D(2)(x)

    c3 = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False, name="c3")(x)
    b3 = tf.keras.layers.BatchNormalization(name="b3")(c3)
    x = tf.keras.layers.ReLU()(b3)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(len(ALL_LABELS), name="head")(x)
    model = tf.keras.Model(inp, out)

    epochs = 20
    batch_size = 96
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2.5e-3,
        decay_steps=epochs * math.ceil(len(X_tr) / batch_size),
        alpha=0.04,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    class_weight = {i: 1.0 for i in range(len(ALL_LABELS))}
    class_weight[ALL_LABELS.index("stop")] = 1.45
    class_weight[ALL_LABELS.index("grasp")] = 1.75

    rng_tf = np.random.default_rng(7)
    best_val = -1.0
    best_weights = None

    for ep in range(1, epochs + 1):
        # Light SpecAugment + slight time roll on training tensors each epoch
        X_ep = X_tr.copy()
        shifts = rng_tf.integers(-5, 6, size=len(X_ep))
        for idx_s, sh in enumerate(shifts):
            if sh != 0:
                X_ep[idx_s] = np.roll(X_ep[idx_s], int(sh), axis=1)
        if ep <= epochs - 2:
            for idx_s in range(len(X_ep)):
                if rng_tf.random() < 0.45:
                    f0 = int(rng_tf.integers(0, 17))
                    X_ep[idx_s, f0 : f0 + int(rng_tf.integers(1, 3)), :, :] = 0.0
                if rng_tf.random() < 0.45:
                    t0_m = int(rng_tf.integers(0, 90))
                    X_ep[idx_s, :, t0_m : t0_m + int(rng_tf.integers(2, 9)), :] = 0.0

        ep_t0 = time.perf_counter()
        hist = model.fit(
            X_ep,
            y_tr,
            batch_size=batch_size,
            epochs=1,
            shuffle=True,
            class_weight=class_weight,
            validation_data=(X_va, y_va),
            verbose=0,
        )
        tr_acc = float(hist.history["accuracy"][0])
        va_acc = float(hist.history["val_accuracy"][0])
        if va_acc >= best_val:
            best_val = va_acc
            best_weights = model.get_weights()
        print(f"Epoch {ep:02d}/{epochs} ({time.perf_counter() - ep_t0:.1f}s) | tr_acc={tr_acc:.4f} | val_acc={va_acc:.4f}", flush=True)

    if best_weights is not None:
        model.set_weights(best_weights)

    # Temperature calibration on val logits ONLY
    val_logits = model.predict(X_va, batch_size=256, verbose=0)

    def _nll(temp: float) -> float:
        scaled = val_logits / max(0.25, temp)
        scaled -= np.max(scaled, axis=1, keepdims=True)
        e = np.exp(scaled)
        p = e / np.sum(e, axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(y_va)), y_va], 1e-9, 1.0))))

    res = minimize_scalar(_nll, bounds=(0.5, 4.0), method="bounded")
    temperature = float(res.x)

    # Validation-only safety calibration: enforce high precision & low false triggers
    is_cmd_val_true = np.array([ALL_LABELS[i] in COMMANDS for i in y_va])
    for t_cand in np.arange(math.ceil(max(temperature, 1.0) * 20.0) / 20.0, 2.01, 0.05):
        v_sc = val_logits / max(0.25, float(t_cand))
        v_sc -= np.max(v_sc, axis=1, keepdims=True)
        v_probs = np.exp(v_sc) / np.sum(np.exp(v_sc), axis=1, keepdims=True)
        v_pred = np.argmax(v_probs, axis=1)
        v_conf = np.max(v_probs, axis=1)
        v_is_cmd_p = np.array([ALL_LABELS[i] in COMMANDS for i in v_pred])
        v_bars = np.array([0.50 if ALL_LABELS[i] == "stop" else 0.85 for i in v_pred])
        v_acc_m = v_is_cmd_p & (v_conf >= v_bars)
        v_hi = float(np.mean(v_pred[v_acc_m] == y_va[v_acc_m])) if np.any(v_acc_m) else 0.0
        v_ft = float(np.mean(v_acc_m[~is_cmd_val_true])) if np.any(~is_cmd_val_true) else 0.0
        if v_hi >= 0.97 and v_ft <= 0.015:
            temperature = float(round(float(t_cand), 4))
            break

    # Evaluate honestly on unseen test split
    te_logits = model.predict(X_te, batch_size=256, verbose=0)
    sc = te_logits / max(0.25, temperature)
    sc -= np.max(sc, axis=1, keepdims=True)
    probs_te = np.exp(sc) / np.sum(np.exp(sc), axis=1, keepdims=True)

    pred = np.argmax(probs_te, axis=1)
    conf = np.max(probs_te, axis=1)
    acc_all = float(np.mean(pred == y_te))
    is_cmd_true = np.array([ALL_LABELS[i] in COMMANDS for i in y_te])
    is_cmd_pred = np.array([ALL_LABELS[i] in COMMANDS for i in pred])
    cmd_acc = float(np.mean(pred[is_cmd_true] == y_te[is_cmd_true]))
    bars = np.array([0.50 if ALL_LABELS[i] == "stop" else 0.85 for i in pred])
    accepted = is_cmd_pred & (conf >= bars)
    hi_acc = float(np.mean(pred[accepted] == y_te[accepted])) if np.any(accepted) else 0.0
    ft_rate = float(np.mean(accepted[~is_cmd_true])) if np.any(~is_cmd_true) else 0.0

    print(
        f"\nUNSEEN TEST -> Acc={acc_all*100:.2f}% | CmdAcc={cmd_acc*100:.2f}% | "
        f"HiConf(>0.85)={hi_acc*100:.2f}% | FalseTrigger={ft_rate*100:.2f}% | T={temperature:.3f}"
    )
    for ci_r, lbl_r in enumerate(ALL_LABELS):
        m_t = y_te == ci_r
        m_p = pred == ci_r
        sup = int(np.sum(m_t))
        rec_c = float(np.mean(pred[m_t] == ci_r)) if sup > 0 else 0.0
        prec_c = float(np.mean(y_te[m_p] == ci_r)) if np.any(m_p) else 0.0
        print(f"  {lbl_r:<10}: support={sup:3d} | recall={rec_c*100:5.1f}% | prec={prec_c*100:5.1f}%")

    # Fold Conv+BN layers and verify exact NumPy parity
    w1a, b1a = fold_conv_bn(model.get_layer("c1a"), model.get_layer("b1a"))
    w1b, b1b = fold_conv_bn(model.get_layer("c1b"), model.get_layer("b1b"))
    w2a, b2a = fold_conv_bn(model.get_layer("c2a"), model.get_layer("b2a"))
    w2b, b2b = fold_conv_bn(model.get_layer("c2b"), model.get_layer("b2b"))
    w3, b3 = fold_conv_bn(model.get_layer("c3"), model.get_layer("b3"))
    dense_w, dense_b = [w.astype(np.float32) for w in model.get_layer("head").get_weights()]

    exported = {
        "labels": np.array(ALL_LABELS),
        "temperature": np.array([temperature], dtype=np.float32),
        "test_acc": np.array([acc_all], dtype=np.float32),
        "cmd_test_acc": np.array([cmd_acc], dtype=np.float32),
        "hi_conf_acc": np.array([hi_acc], dtype=np.float32),
        "false_trigger_rate": np.array([ft_rate], dtype=np.float32),
        "w1a": w1a, "b1a": b1a,
        "w1b": w1b, "b1b": b1b,
        "w2a": w2a, "b2a": b2a,
        "w2b": w2b, "b2b": b2b,
        "w3": w3, "b3": b3,
        "dense_w": dense_w, "dense_b": dense_b,
    }
    np.savez_compressed(str(out_npz), **exported)

    # Parity & latency check for pure NumPy forward pass
    t_lat = []
    max_diff = 0.0
    for idx_chk in range(min(30, len(X_te))):
        tl0 = time.perf_counter()
        np_lg = numpy_cnn_logits(X_te[idx_chk], exported)
        t_lat.append((time.perf_counter() - tl0) * 1000.0)
        max_diff = max(max_diff, float(np.max(np.abs(np_lg - te_logits[idx_chk]))))

    print(
        f"Saved pure-NumPy CNN weights: {out_npz} ({out_npz.stat().st_size // 1024} KB) | "
        f"TF-vs-NumPy max logit diff={max_diff:.2e} | Avg NumPy infer={np.mean(t_lat):.2f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
