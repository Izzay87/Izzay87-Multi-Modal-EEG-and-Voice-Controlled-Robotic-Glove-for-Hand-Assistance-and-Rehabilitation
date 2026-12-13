"""
Preprocess Authentic `nm000233` (BCI Competition 2020 Track 4 — Upper-Limb Grasping)
& Synchronize All Four Cortical EEG Datasets (`nm000178` + `nm000233` + `BCI IV 2a` + `BCI IV 2b`).

Outputs in project root:
  1. `Preprocessed nm000233 Grasp Data set.csv`
       - Synchronized 11 motor-strip channels: ["FC3", "FCz", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4"]
       - 125 Hz, [+0.50, +3.50) s (375 samples/channel) in uV, 0.5-38 Hz zero-phase bandpass, CAR referenced
       - 3 authentic grasp classes:
           0 -> Cylindrical Grasp (target_object = "BOTTLE")
           1 -> Spherical Grasp   (target_object = "BALL")
           2 -> Lumbrical Grasp   (target_object = "CUBE")
  2. `Preprocessed BCI IV 2a 2b nm000178 nm000233 Combined Data set.csv`
       - Unified shared 3-channel ["C3", "Cz", "C4"] @ 125 Hz, 375 samples (uV) across all 4 datasets
       - Includes both 8-class `target_label` (Rest, Palmar, Lateral, Cylindrical, Spherical, Lumbrical, Left MI, Right MI)
         and 4-class `functional_label` (Open/Rest, Active Object Grasp, Left Hand MI, Right Hand MI).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from mne.decoding import CSP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bci_voice_core import SAMPLES_PER_TRIAL as SAMPLES_PER_TRIAL_2B, SynchronizedStage1EEGEngine  # noqa: E402

COMMON_11_CHS = ["FC3", "FCz", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4"]
FS_RAW = 250.0
FS_SYNC = 125.0
N_TIMES_SYNC = 375

RAW_DEFAULT_DIR = Path(
    r"C:\Users\mohiz\.gemini\antigravity\brain\bc2eaf59-9037-4a74-b333-24337bdd298f\scratch\nm000233_raw"
)

NM233_META = {
    0: ("Cylindrical Grasp", "BOTTLE"),
    1: ("Spherical Grasp", "BALL"),
    2: ("Lumbrical Grasp", "CUBE"),
}


def preprocess_nm000233(project_root: Path, raw_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """Load `train_subXX.mat` + `val_subXX.mat` for subjects 1..5 and export synchronized 11-ch CSV."""
    sos_bp = signal.butter(4, [0.5, 38.0], btype="bandpass", fs=FS_RAW, output="sos")
    rows_meta: List[Tuple[str, str, int, str, str, int]] = []
    X_chunks: List[np.ndarray] = []

    sub_files = sorted(raw_dir.glob("*_sub*.mat"))
    if not sub_files:
        raise FileNotFoundError(f"No nm000233 .mat files found in {raw_dir}")

    # Group by subject order sub01..sub05, train then val
    pairs: List[Tuple[str, str, Path]] = []
    for sub_num in range(1, 6):
        sub_tag = f"sub-{sub_num}"
        for sess_tag, prefix in (("ses-1_train", "train"), ("ses-2_val", "val")):
            fp = raw_dir / f"{prefix}_sub{sub_num:02d}.mat"
            if fp.is_file():
                pairs.append((sub_tag, sess_tag, fp))

    artifact_dropped = 0
    for sub_tag, sess_tag, fp in pairs:
        mat = sio.loadmat(str(fp), squeeze_me=True, struct_as_record=False)
        epo = mat["epo"]
        x_raw = np.asarray(epo.x, dtype=np.float64)  # (2501, 60, N)
        t_ms = np.asarray(epo.t, dtype=np.float64)
        clab = [str(c).strip() for c in epo.clab]
        y_oh = np.asarray(epo.y, dtype=np.int64)      # (3, N)
        y_idx = np.argmax(y_oh, axis=0)               # 0=Cylindrical, 1=Spherical, 2=Lumbrical
        cls_names_file = [str(c).strip() for c in epo.className]
        assert cls_names_file == ["Cylindrical", "Spherical", "Lumbrical"], f"Unexpected className: {cls_names_file}"

        # Slice time axis cleanly relative to t=500..3500 ms (750 samples @ 250 Hz)
        idx_start = int(np.searchsorted(t_ms, 500.0))
        idx_end = idx_start + 750

        # Transpose to (N_trials, 60_ch, T)
        x_nct = np.transpose(x_raw, (2, 1, 0))
        # Physical CAR across {60 measured channels + online FCz reference (=0)}
        fcz_zero = np.zeros((x_nct.shape[0], 1, x_nct.shape[2]), dtype=np.float64)
        x_61 = np.concatenate([x_nct, fcz_zero], axis=1)
        x_61 = x_61 - np.mean(x_61, axis=1, keepdims=True)
        clab_61 = clab + ["FCz"]
        ch_idx = [clab_61.index(ch) for ch in COMMON_11_CHS]
        x_11 = x_61[:, ch_idx, :]

        # Zero-phase 0.5-38 Hz bandpass on full 10s trial BEFORE cropping imagery window
        x_11 = signal.sosfiltfilt(sos_bp, x_11, axis=-1)
        x_win250 = x_11[:, :, idx_start:idx_end]  # (N, 11, 750)
        x_125 = signal.resample_poly(x_win250, up=1, down=2, axis=-1)  # (N, 11, 375)
        x_125 = x_125 - np.mean(x_125, axis=-1, keepdims=True)

        # Peak amplitude artifact filter (|x| <= 150 uV)
        peaks = np.max(np.abs(x_125), axis=(1, 2))
        keep_mask = peaks <= 150.0
        artifact_dropped += int(np.sum(~keep_mask))

        for tr_i in np.flatnonzero(keep_mask):
            lbl = int(y_idx[tr_i])
            cname, obj = NM233_META[lbl]
            rows_meta.append((sub_tag, sess_tag, int(tr_i), cname, obj, lbl))
        X_chunks.append(x_125[keep_mask])

    X_all = np.concatenate(X_chunks, axis=0)  # (N_clean, 11, 375)
    assert not np.isnan(X_all).any(), "NaNs detected in preprocessed nm000233 tensor!"

    # Evaluate LFTD (0.5-3 Hz MRCP) + 6-Band FB-RiemTS per subject (mirrors nm000178 Stage 1 decoder)
    sub_scores: Dict[str, Tuple[float, float]] = {}
    sos_lp3 = signal.butter(3, 3.0, btype="lowpass", fs=FS_SYNC, output="sos")
    sos_fb = [
        signal.butter(3, [lo, hi], btype="bandpass", fs=FS_SYNC, output="sos")
        for lo, hi in ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 18.0), (18.0, 26.0), (26.0, 36.0))
    ]
    sub_col = np.array([r[0] for r in rows_meta])
    y_col = np.array([r[5] for r in rows_meta], dtype=int)

    for s_tag in sorted(set(sub_col), key=lambda s: int(s.split("-")[1])):
        m = sub_col == s_tag
        Xs = X_all[m][:, :, 187:375]  # [2.0, 3.5) s motor imagery window (matches nm000178 187:375)
        # Also concatenate multi-window augmented features
        Xw_base = X_all[m]
        ys = y_col[m]
        idx_tr, idx_te = train_test_split(np.arange(len(ys)), test_size=0.20, stratify=ys, random_state=42)
        win_starts = (0, 94, 187)
        Xw_tr = np.concatenate([Xw_base[idx_tr, :, ws : ws + 188] for ws in win_starts], axis=0)
        yw_tr = np.tile(ys[idx_tr], len(win_starts))
        Xw_te = Xw_base[idx_te, :, 187:375]
        yw_te = ys[idx_te]

        def _feat(X_win: np.ndarray, refs: List[np.ndarray] | None = None) -> Tuple[np.ndarray, List[np.ndarray]]:
            lp = signal.sosfiltfilt(sos_lp3, X_win, axis=-1)
            mrcp = lp[:, :, :175].reshape(len(X_win), 11, 7, 25).mean(axis=-1).reshape(len(X_win), -1)
            parts = [mrcp]
            out_refs: List[np.ndarray] = []
            for bi, sb in enumerate(sos_fb):
                xb = signal.sosfiltfilt(sb, X_win, axis=-1)
                covs = SynchronizedStage1EEGEngine._fast_lwf_covs(xb)
                rm = None if refs is None else refs[bi]
                f_b, rm_o = SynchronizedStage1EEGEngine._rts_project(covs, ref_mean=rm)
                out_refs.append(rm_o)
                parts.append(f_b)
            return np.hstack(parts), out_refs

        F_tr, refs_s = _feat(Xw_tr, None)
        F_te, _ = _feat(Xw_te, refs_s)
        clf = Pipeline([("Sc", StandardScaler()), ("LR", LogisticRegression(C=0.05, max_iter=500, random_state=42))])
        clf.fit(F_tr, yw_tr)
        acc_ho = float(np.mean(clf.predict(F_te) == yw_te))

        F_full, _ = _feat(Xw_base[:, :, 187:375], refs_s)
        acc_cv = float(np.mean(cross_val_score(clf, F_full, ys, cv=StratifiedKFold(5, shuffle=True, random_state=42))))
        sub_scores[s_tag] = (acc_ho, acc_cv)

    # Flatten to DataFrame and export (matches Ch{c}_T{t} convention across all workspace CSVs)
    ch_cols = [f"Ch{c}_T{t}" for c in range(11) for t in range(N_TIMES_SYNC)]
    X_flat = np.round(X_all.reshape(len(X_all), 11 * N_TIMES_SYNC).astype(np.float32), 4)
    df_meta = pd.DataFrame(
        rows_meta,
        columns=["subject_id", "session_id", "trial_idx", "class_name", "target_object", "target_label"],
    )
    df_sig = pd.DataFrame(X_flat, columns=ch_cols)
    df_out = pd.concat([df_meta, df_sig], axis=1)

    out_csv = project_root / "Preprocessed nm000233 Grasp Data set.csv"
    df_out.to_csv(str(out_csv), index=False)

    print(
        f"[nm000233] Exported {out_csv.name}: shape={df_out.shape}, NaNs={int(df_out.isna().sum().sum())}, "
        f"artifact_dropped={artifact_dropped}"
    )
    print("[nm000233] Class counts:", df_out["class_name"].value_counts().to_dict())
    print("[nm000233] Object counts:", df_out["target_object"].value_counts().to_dict())
    for k_s, (ah, ac) in sub_scores.items():
        print(f"  {k_s}: 11-ch LFTD+FB-RiemTS holdout={ah*100:.2f}% | 5-CV={ac*100:.2f}%")

    return df_out, sub_scores


def synchronize_all_four_datasets(project_root: Path, df_nm233: pd.DataFrame) -> None:
    """
    Synchronize nm000178 + nm000233 + BCI IV 2a + BCI IV 2b on the shared
    3-channel ["C3", "Cz", "C4"] @ 125 Hz, 375 samples (uV) cortical bus.
    """
    c345_cols = [f"Ch{c}_T{t}" for c in range(3) for t in range(N_TIMES_SYNC)]
    records_meta: List[Tuple[str, str, int, str, str, int, int]] = []
    X3_list: List[np.ndarray] = []

    # 1. nm000178 (11 ch: C3=3, Cz=5, C4=7) -> target_label 0=Open/Rest, 1=Palmar(GLASS), 2=Lateral(SPOON)
    nm178_p = project_root / "Preprocessed nm000178 Data set.csv"
    df_178 = pd.read_csv(str(nm178_p))
    sig_178_cols = [c for c in df_178.columns if c.startswith("Ch")]
    x_178_11 = df_178[sig_178_cols].to_numpy(dtype=np.float32).reshape(len(df_178), 11, N_TIMES_SYNC)
    x_178_3 = x_178_11[:, [3, 5, 7], :]
    x_178_3 = x_178_3 - np.mean(x_178_3, axis=-1, keepdims=True)
    obj_178 = {0: ("Open/Rest", "NONE", 0, 0), 1: ("Palmar Grasp", "GLASS", 1, 1), 2: ("Lateral Grasp", "SPOON", 2, 1)}
    for sid, tidx, yv in zip(df_178["subject_id"], df_178["trial_idx"], df_178["target_label"]):
        cname, obj, tgt, func = obj_178[int(yv)]
        records_meta.append(("nm000178", str(sid), int(tidx), cname, obj, tgt, func))
    X3_list.append(x_178_3)

    # 2. nm000233 (11 ch: C3=3, Cz=5, C4=7) -> target_label 3=Cylindrical(BOTTLE), 4=Spherical(BALL), 5=Lumbrical(CUBE)
    sig_233_cols = [c for c in df_nm233.columns if c.startswith("Ch")]
    x_233_11 = df_nm233[sig_233_cols].to_numpy(dtype=np.float32).reshape(len(df_nm233), 11, N_TIMES_SYNC)
    x_233_3 = x_233_11[:, [3, 5, 7], :]
    x_233_3 = x_233_3 - np.mean(x_233_3, axis=-1, keepdims=True)
    for sid, sess, tidx, cname, obj, yv in zip(
        df_nm233["subject_id"], df_nm233["session_id"], df_nm233["trial_idx"],
        df_nm233["class_name"], df_nm233["target_object"], df_nm233["target_label"]
    ):
        tgt = 3 + int(yv)
        records_meta.append(("nm000233", f"{sid}_{sess}", int(tidx), str(cname), str(obj), tgt, 1))
    X3_list.append(x_233_3)

    # 3. BCI IV 2a (22 ch: C3=Ch7, Cz=Ch9, C4=Ch11) -> target_label 6=Left MI (CUBE/SPOON), 7=Right MI (BOTTLE)
    b2a_p = project_root / "Preprocessed BCI IV 2a Data set.csv"
    df_2a = pd.read_csv(str(b2a_p))
    sig_2a_cols = [c for c in df_2a.columns if c.startswith("Ch")]
    x_2a_22 = df_2a[sig_2a_cols].to_numpy(dtype=np.float32).reshape(len(df_2a), 22, N_TIMES_SYNC)
    x_2a_3 = x_2a_22[:, [7, 9, 11], :]
    x_2a_3 = x_2a_3 - np.mean(x_2a_3, axis=-1, keepdims=True)
    for sid, tidx, yv in zip(df_2a["subject_id"], df_2a["trial_idx"], df_2a["target_label"]):
        if int(yv) == 0:
            records_meta.append(("BCI_IV_2a", str(sid), int(tidx), "Left Hand MI", "CUBE", 6, 2))
        else:
            records_meta.append(("BCI_IV_2a", str(sid), int(tidx), "Right Hand MI", "BOTTLE", 7, 3))
    X3_list.append(x_2a_3)

    # 4. BCI IV 2b (6 ch w/ 3 EOG stripped: :3 @ 250 Hz -> *1e6 uV, decimate 250:1000:2 -> 375)
    b2b_p = project_root / "Preprocessed BCI IV 2b Data set.csv"
    raw_2b = np.genfromtxt(str(b2b_p), delimiter=",", skip_header=1)
    x_2b_3 = (raw_2b[:, :-1].reshape(raw_2b.shape[0], 6, SAMPLES_PER_TRIAL_2B)[:, :3, 250:1000:2] * 1e6).astype(np.float32)
    x_2b_3 = x_2b_3 - np.mean(x_2b_3, axis=-1, keepdims=True)
    y_2b = raw_2b[:, -1].astype(int)
    for i_b, yv in enumerate(y_2b):
        if int(yv) == 0:
            records_meta.append(("BCI_IV_2b", "B0101T", i_b, "Left Hand MI", "SPOON", 6, 2))
        else:
            records_meta.append(("BCI_IV_2b", "B0101T", i_b, "Right Hand MI", "BALL", 7, 3))
    X3_list.append(x_2b_3)

    X3_all = np.concatenate(X3_list, axis=0)
    assert not np.isnan(X3_all).any(), "NaNs in 4-dataset combined matrix!"

    df_m = pd.DataFrame(
        records_meta,
        columns=["dataset_id", "subject_id", "trial_idx", "class_name", "target_object", "target_label", "functional_label"],
    )
    X3_flat = np.round(X3_all.reshape(len(X3_all), 3 * N_TIMES_SYNC), 4)
    df_s = pd.DataFrame(X3_flat, columns=c345_cols)
    df_comb = pd.concat([df_m, df_s], axis=1)

    comb_csv = project_root / "Preprocessed BCI IV 2a 2b nm000178 nm000233 Combined Data set.csv"
    df_comb.to_csv(str(comb_csv), index=False)

    # Verify global 4-class functional accuracy on strictly 3 shared C3/Cz/C4 channels (80/20 stratified holdout)
    strat = df_comb["dataset_id"] + "_" + df_comb["target_label"].astype(str)
    tr_idx, te_idx = train_test_split(np.arange(len(df_comb)), test_size=0.20, stratify=strat, random_state=42)
    sos_8_32 = signal.butter(4, [8.0, 32.0], btype="bandpass", fs=FS_SYNC, output="sos")
    X_f = np.ascontiguousarray(signal.sosfiltfilt(sos_8_32, X3_all.astype(np.float64), axis=-1))
    y_func = df_comb["functional_label"].to_numpy(dtype=int)

    pipe_4cls = Pipeline([
        ("CSP", CSP(n_components=3, reg="ledoit_wolf", log=True, norm_trace=False)),
        ("Sc", StandardScaler()),
        ("SVM", SVC(kernel="rbf", C=2.0, class_weight="balanced")),
    ])
    pipe_4cls.fit(X_f[tr_idx], y_func[tr_idx])
    acc_4 = float(np.mean(pipe_4cls.predict(X_f[te_idx]) == y_func[te_idx]))

    print(
        f"[4-DATASET SYNC] Exported {comb_csv.name}: shape={df_comb.shape}, "
        f"NaNs={int(df_comb.isna().sum().sum())}"
    )
    print("[4-DATASET SYNC] Breakdown by dataset:", df_comb["dataset_id"].value_counts().to_dict())
    print("[4-DATASET SYNC] Breakdown by class_name:", df_comb["class_name"].value_counts().to_dict())
    print("[4-DATASET SYNC] Breakdown by object:", df_comb["target_object"].value_counts().to_dict())
    print(f"[4-DATASET SYNC] Shared 3-Ch CSP+SVM 4-Class Functional Holdout Accuracy: {acc_4*100:.2f}%")


def main() -> int:
    t0 = time.perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = Path(os.environ.get("NM000233_RAW_DIR", str(RAW_DEFAULT_DIR)))
    df_233, _ = preprocess_nm000233(project_root, raw_dir)
    synchronize_all_four_datasets(project_root, df_233)
    print(f"Completed in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
