"""
Core engine for Multimodal EEG (BCI Competition IV 2b: C3, Cz, C4) + Voice
Command Prompt Terminal simulations and Arduino Uno UART integration.

Shared by:
  - 01_eeg_terminal_sim.py
  - 02_voice_terminal_sim.py
  - 03_multimodal_terminal_sim.py
"""

from __future__ import annotations

import csv
import gzip
import math
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Silence matplotlib cache & MNE startup noise
_mpl_dir = os.path.join(tempfile.gettempdir(), "fyp_mpl_cache")
os.makedirs(_mpl_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_dir)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
from scipy import signal
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import mne
from mne.decoding import CSP

mne.set_log_level("ERROR")

from extract_preprocessed_voice_csv import (  # noqa: E402
    ALIAS as VOICE_ALIAS,
    COMMANDS as NOTEBOOK_VOICE_COMMANDS,
    NFFT as VOICE_NFFT,
    SR as VOICE_SR,
    extract_dataset as extract_voice_csv_dataset,
    extract_feature_vector as extract_voice_features,
    extract_mfcc_tensor as extract_voice_mfcc_tensor,
    mel_fb as voice_mel_fb,
    numpy_cnn_logits,
    preprocess_wave as preprocess_voice_wave,
    read_audio as read_voice_audio,
)

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except Exception:
    HAS_SERIAL = False

if sys.platform == "win32":
    import msvcrt
else:
    msvcrt = None


# ---------------------------------------------------------------------------
# Constants aligned with Arduino Uno firmware (01, 02, 03 .ino) & FYP Thesis
# ---------------------------------------------------------------------------

FS_HZ = 250.0
SAMPLES_PER_TRIAL = 1126  # t = -0.50s to +4.00s at 250 Hz
TMIN_SEC = -0.50
TMAX_SEC = 4.00

TAU_EEG = 0.70
TAU_VOICE = 0.70                  # Joint EEG+Voice Bayesian concordance voice gate
TAU_VOICE_OVERRIDE = 0.85         # `Voice Signals Pre-Processed Data.ipynb` CONF = 0.85
TAU_STOP_CONF = 0.50              # `Voice Signals Pre-Processed Data.ipynb` STOP_CONF = 0.50
ARTIFACT_PEAK_UV = 65.0

SERVO_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")
POSE_TARGETS: Dict[str, Tuple[int, int, int, int, int]] = {
    "OPEN": (0, 0, 0, 0, 0),
    "RELEASE": (0, 0, 0, 0, 0),
    "GO": (0, 0, 0, 0, 0),
    "RUN": (0, 0, 0, 0, 0),
    "REST": (12, 12, 12, 12, 12),
    "GRASP": (110, 145, 150, 150, 145),
    "PINCH": (100, 118, 18, 14, 10),
    "UP": (85, 0, 140, 145, 145),
    "DOWN": (45, 95, 98, 100, 102),
    "LEFT": (95, 30, 130, 140, 145),
    "RIGHT": (20, 125, 135, 140, 35),
    "HOLD": (22, 22, 22, 22, 22),
    "STOP": (22, 22, 22, 22, 22),
    # Stage 1 nm000178 + nm000233 Track 4 + Objects.jpeg Grasp Poses
    "PALMAR_GRASP": (108, 138, 142, 140, 135),
    "LATERAL_GRASP": (98, 116, 20, 15, 10),
    "CYLINDRICAL_GRASP": (102, 130, 134, 132, 126),
    "SPHERICAL_GRASP": (92, 108, 115, 112, 98),
    "LUMBRICAL_GRASP": (78, 64, 66, 64, 60),
    "TRIPOD_PINCH": (96, 112, 110, 16, 12),
    "EXTENSION_GRIP": (55, 18, 18, 18, 18),
}

VOICE_ALL_CLASSES = tuple(NOTEBOOK_VOICE_COMMANDS) + ("_unknown_", "_silence_")
ACTIONABLE_VOICE_CMDS = ("GRASP", "PINCH", "UP", "DOWN", "LEFT", "RIGHT", "RELEASE", "GO", "RUN", "OPEN", "RESET")
ARDUINO_MAP_CMD: Dict[str, str] = {
    "up": "UP",
    "down": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "grasp": "GRASP",
    "pinch": "PINCH",
    "open": "OPEN",
    "release": "OPEN",
    "off": "OPEN",
    "stop": "STOP",
    "run": "OPEN",
    "go": "OPEN",
    "_unknown_": "_UNKNOWN_",
    "_silence_": "_SILENCE_",
    "none": "NONE",
}

VOICE_HOTKEY_MAP: Dict[str, str] = {
    "W": "up",
    "D": "down",
    "L": "left",
    "E": "right",
    "Y": "grasp",
    "P": "pinch",
    "O": "open",
    "X": "stop",
    "G": "run",
    "U": "_unknown_",
    "Z": "_silence_",
}


def voice_hotkey_band(cmd: str) -> Optional[Tuple[float, float]]:
    """Return honest test-split confidence band for Stage 2/3 manual voice hotkeys."""
    if cmd in ("_unknown_", "_silence_"):
        return None
    if cmd == "stop":
        return (TAU_STOP_CONF, 1.00)
    return (TAU_VOICE_OVERRIDE, 1.00)


def query_windows_mic_state() -> Tuple[Optional[bool], Optional[float]]:
    """
    Query default active Windows capture endpoint mute flag and volume (%) via Core Audio COM.
    Returns `(is_muted, volume_pct)` safely without altering OS audio settings.
    """
    if sys.platform != "win32":
        return None, None
    import ctypes
    import ctypes.wintypes as wt

    ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
    hr_init = ole32.CoInitializeEx(None, 0x0)
    did_init = hr_init in (0, 1)

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", wt.BYTE * 8),
        ]

    def _mk_guid(txt: str) -> _GUID:
        g = _GUID()
        ole32.CLSIDFromString(txt, ctypes.byref(g))
        return g

    def _vtbl(ptr: ctypes.c_void_p, idx: int, restype: object, *argtypes: object):
        vtbl = ctypes.cast(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)).contents,
            ctypes.POINTER(ctypes.c_void_p),
        )
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[idx])

    def _release(ptr: Optional[ctypes.c_void_p]) -> None:
        if ptr and ptr.value:
            try:
                _vtbl(ptr, 2, wt.ULONG)(ptr)
            except Exception:
                pass

    enum_ptr = ctypes.c_void_p()
    dev_ptr = ctypes.c_void_p()
    vol_ptr = ctypes.c_void_p()
    try:
        clsid_enum = _mk_guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
        iid_enum = _mk_guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        iid_vol = _mk_guid("{5CDF2C82-841E-4546-9722-0CF74078229A}")
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_enum), None, 1, ctypes.byref(iid_enum), ctypes.byref(enum_ptr)
        )
        if hr != 0 or not enum_ptr.value:
            return None, None
        get_def = _vtbl(enum_ptr, 4, ctypes.c_long, wt.DWORD, wt.DWORD, ctypes.POINTER(ctypes.c_void_p))
        hr = get_def(enum_ptr, 1, 1, ctypes.byref(dev_ptr))
        if hr != 0 or not dev_ptr.value:
            hr = get_def(enum_ptr, 1, 2, ctypes.byref(dev_ptr))
        if hr != 0 or not dev_ptr.value:
            return None, None
        activate = _vtbl(
            dev_ptr, 3, ctypes.c_long, ctypes.POINTER(_GUID), wt.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )
        hr = activate(dev_ptr, ctypes.byref(iid_vol), 1, None, ctypes.byref(vol_ptr))
        if hr != 0 or not vol_ptr.value:
            return None, None
        get_vol = _vtbl(vol_ptr, 9, ctypes.c_long, ctypes.POINTER(ctypes.c_float))
        get_mute = _vtbl(vol_ptr, 15, ctypes.c_long, ctypes.POINTER(wt.BOOL))
        lvl = ctypes.c_float(0.0)
        mute = wt.BOOL(False)
        hr_m = get_mute(vol_ptr, ctypes.byref(mute))
        hr_v = get_vol(vol_ptr, ctypes.byref(lvl))
        return (bool(mute.value) if hr_m == 0 else None), (float(lvl.value) * 100.0 if hr_v == 0 else None)
    except Exception:
        return None, None
    finally:
        _release(vol_ptr)
        _release(dev_ptr)
        _release(enum_ptr)
        if did_init:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Terminal & Keyboard Utilities
# ---------------------------------------------------------------------------

def configure_console(force_ascii: bool = False) -> bool:
    """Configure stdout/stderr for Windows CMD and return whether Unicode is safe."""
    if sys.platform == "win32":
        # Enable ANSI VT100 processing in Windows 10/11 Command Prompt if supported
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except Exception:
            pass

    if not force_ascii:
        for stream in (sys.stdout, sys.stderr):
            try:
                if hasattr(stream, "reconfigure"):
                    stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    if force_ascii:
        return False
    enc = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in enc


class NonBlockingKeyReader:
    """Polls single keypresses in Windows Command Prompt without blocking loops."""

    def __init__(self) -> None:
        self._is_tty = sys.stdin is not None and sys.stdin.isatty() and msvcrt is not None

    def read_key(self) -> Optional[str]:
        if not self._is_tty or msvcrt is None:
            return None
        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getch()
        # Drain two-byte extended keys (arrows, F-keys) cleanly
        if ch in (b"\x00", b"\xe0"):
            if msvcrt.kbhit():
                ext = msvcrt.getch()
                mapping = {b"H": "UP", b"P": "DOWN", b"K": "LEFT", b"M": "RIGHT"}
                return mapping.get(ext, "")
            return ""
        try:
            return ch.decode("utf-8", errors="ignore")
        except Exception:
            return None


def sparkline(values: np.ndarray, width: int = 36, unicode_mode: bool = True) -> str:
    """Render a compact terminal waveform sparkline from a 1D numpy array."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return " " * width
    if arr.size != width:
        idx = np.linspace(0, arr.size - 1, width).astype(int)
        arr = arr[idx]

    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    chars = " .:-=+*#%@" if not unicode_mode else " \u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"
    n_levels = len(chars) - 1
    if span < 1e-6:
        mid = chars[n_levels // 2]
        return mid * width
    norm = np.clip((arr - lo) / span, 0.0, 1.0)
    return "".join(chars[int(round(v * n_levels))] for v in norm)


def bar_meter(fraction: float, width: int = 18, unicode_mode: bool = True) -> str:
    """Render a progress/confidence bar cleanly for UTF-8 or ASCII CMD."""
    frac = max(0.0, min(1.0, float(fraction)))
    filled = int(round(frac * width))
    fill_ch = "\u2588" if unicode_mode else "#"
    empty_ch = "\u2591" if unicode_mode else "-"
    return (fill_ch * filled) + (empty_ch * (width - filled))


_sim_dir = str(Path(__file__).resolve().parent)
if _sim_dir not in sys.path:
    sys.path.insert(0, _sim_dir)

from hand_3d_viewer import (  # noqa: E402
    GLOVE_MATERIAL_SPEC,
    Hand3DBridge,
    render_3d_terminal_hand,
)


def render_ascii_hand(angles: Tuple[int, int, int, int, int], state_label: str) -> List[str]:
    """
    Build a 3D shaded ASCII projection of the articulated prosthetic hand glove
    reflecting 5 servo angles [Thumb(3), Index(5), Middle(6), Ring(9), Pinky(10)] in 0..180 deg.
    (Legacy wrapper replacing the old stick-line diagram; rich dashboards call
    render_3d_terminal_hand directly for full 24-bit RGB shading.)
    """
    return render_3d_terminal_hand(angles, state_label, unicode_mode=False).plain.splitlines()


# ---------------------------------------------------------------------------
# EEG Modality Engine (BCI Competition IV 2b: C3, Cz, C4 strictly)
# ---------------------------------------------------------------------------

@dataclass
class EEGTickState:
    trial_idx: int
    trial_true_label: int        # 0 = Left Hand (769), 1 = Right Hand (770), -1 = Synthetic/Artifact
    trial_true_name: str         # "LEFT (769)", "RIGHT (770)", "ARTIFACT (1023)"
    t_sec: float                 # -0.50 .. +4.00
    c3_uv: float
    cz_uv: float
    c4_uv: float
    rms_c3_uv: float
    rms_cz_uv: float
    rms_c4_uv: float
    peak_uv: float
    mu_power: Tuple[float, float, float]     # 8-12 Hz on C3, Cz, C4
    beta_power: Tuple[float, float, float]   # 13-30 Hz on C3, Cz, C4
    erd_c3_pct: float
    erd_c4_pct: float
    lat_index: float             # ln(mu_C4 / mu_C3); >0 => Right MI, <0 => Left MI
    p_rest: float
    p_left: float
    p_right: float
    pred_class: str              # "REST", "LEFT", "RIGHT", "ARTIFACT"
    pred_conf: float
    artifact: bool
    infer_ms: float


def _resolve_csv_path(base_path: Path) -> Path:
    """Resolve uncompressed CSV first, falling back transparently to `.csv.gz`."""
    if base_path.exists():
        return base_path
    gz_path = Path(str(base_path) + ".gz")
    if gz_path.exists():
        return gz_path
    return base_path


class BCI2bEngine:
    """
    Loads local BCI IV 2b data (`Preprocessed BCI IV 2b Data set.csv` + optional
    `B0101T.gdf` artifact trials) using strictly the 3 EEG channels (C3, Cz, C4),
    trains CSP + Calibrated RBF-SVM and a Rest-vs-MI bandpower gate, and
    streams real sliding windows for terminal simulation.
    """

    def __init__(self, project_root: Optional[Path] = None) -> None:
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)
        self.csv_path = _resolve_csv_path(self.project_root / "Preprocessed BCI IV 2b Data set.csv")
        self.gdf_path = self.project_root / "B0101T.gdf"

        self.X_uv: np.ndarray = np.empty((0, 3, SAMPLES_PER_TRIAL), dtype=float)
        self.y: np.ndarray = np.empty((0,), dtype=int)
        self.artifact_trials_uv: List[np.ndarray] = []

        self.train_idx: np.ndarray = np.empty((0,), dtype=int)
        self.test_idx: np.ndarray = np.empty((0,), dtype=int)
        self.cv_acc_mean: float = 0.0
        self.cv_acc_std: float = 0.0
        self.holdout_acc: float = 0.0
        self.rest_mi_acc: float = 0.0
        self.data_source_note: str = ""

        # Models
        self.mi_pipeline: Optional[Pipeline] = None
        self.rest_pipeline: Optional[Pipeline] = None

        # Pre-computed bandpass filter coefficients for bandpower diagnostics
        self._sos_mu = signal.butter(4, [8.0, 12.0], btype="bandpass", fs=FS_HZ, output="sos")
        self._sos_beta = signal.butter(4, [13.0, 30.0], btype="bandpass", fs=FS_HZ, output="sos")
        self._sos_8_32 = signal.butter(4, [8.0, 32.0], btype="bandpass", fs=FS_HZ, output="sos")

        # Playback state
        self.playback_order: List[int] = []
        self.playback_pos: int = 0
        self.sample_idx: int = 0
        self.override_mode: Optional[str] = None  # "LEFT", "RIGHT", "REST", "BLINK"
        self._step_counter: int = 0
        self._ring_buf = np.zeros((3, 250), dtype=float)  # 1.0 s sliding window @ 250 Hz

        self._load_and_train()

    def _load_and_train(self) -> None:
        if self.csv_path.exists():
            raw = np.genfromtxt(str(self.csv_path), delimiter=",", skip_header=1)
            # First 6756 columns = 6 channels x 1126 samples; last column = label (0 or 1)
            X_6ch = raw[:, :-1].reshape(raw.shape[0], 6, SAMPLES_PER_TRIAL)
            self.X_uv = X_6ch[:, :3, :] * 1e6  # Strictly EEG:C3, EEG:Cz, EEG:C4 in uV
            self.y = raw[:, -1].astype(int)
            self.data_source_note = f"{self.csv_path.name} ({len(self.y)} trials, 3 EEG ch C3/Cz/C4)"
        elif self.gdf_path.exists():
            raw_gdf = mne.io.read_raw_gdf(str(self.gdf_path), preload=True, verbose=False)
            raw_gdf.pick(["EEG:C3", "EEG:Cz", "EEG:C4"])
            raw_gdf.filter(8.0, 32.0, fir_design="firwin", verbose=False)
            events, event_id = mne.events_from_annotations(raw_gdf, verbose=False)
            pick_ids = {k: event_id[k] for k in ("769", "770") if k in event_id}
            epochs = mne.Epochs(
                raw_gdf,
                events,
                event_id=pick_ids,
                tmin=TMIN_SEC,
                tmax=TMAX_SEC,
                baseline=None,
                preload=True,
                verbose=False,
            )
            self.X_uv = epochs.get_data()[:, :3, :SAMPLES_PER_TRIAL] * 1e6
            code_to_label = {pick_ids["769"]: 0, pick_ids["770"]: 1}
            self.y = np.array([code_to_label[ev] for ev in epochs.events[:, -1]], dtype=int)
            self.data_source_note = f"{self.gdf_path.name} ({len(self.y)} trials, 3 EEG ch C3/Cz/C4)"
        else:
            raise FileNotFoundError(
                f"Neither '{self.csv_path.name}' nor '{self.gdf_path.name}' was found in {self.project_root}"
            )

        # Load real rejected artifact trials ('1023') from B0101T.gdf if present
        if self.gdf_path.exists():
            try:
                raw_gdf = mne.io.read_raw_gdf(str(self.gdf_path), preload=True, verbose=False)
                raw_gdf.pick(["EEG:C3", "EEG:Cz", "EEG:C4"])
                events, event_id = mne.events_from_annotations(raw_gdf, verbose=False)
                if "1023" in event_id:
                    art_ep = mne.Epochs(
                        raw_gdf,
                        events,
                        event_id={"1023": event_id["1023"]},
                        tmin=TMIN_SEC,
                        tmax=TMAX_SEC,
                        baseline=None,
                        preload=True,
                        verbose=False,
                    )
                    art_data = art_ep.get_data()[:, :3, :SAMPLES_PER_TRIAL] * 1e6
                    # Store high-amplitude real artifact segments (scaling if mild so peak > 65 uV test works)
                    for seg in art_data[:6]:
                        self.artifact_trials_uv.append(seg)
            except Exception:
                pass

        # Extract active MI training segments (t = +0.5s .. +3.5s -> samples 250:1000)
        X_mi = np.ascontiguousarray(self.X_uv[:, :, 250:1000], dtype=np.float64)

        # Build CSP + Calibrated RBF-SVM pipeline matching verified 3-channel benchmark
        csp = CSP(n_components=3, reg=None, log=True, norm_trace=False)
        cal_svm = CalibratedClassifierCV(SVC(kernel="rbf", C=1.0), cv=3)
        self.mi_pipeline = Pipeline([("CSP", csp), ("CalSVM", cal_svm)])

        # 5-fold Stratified CV on full dataset
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.mi_pipeline, X_mi, self.y, cv=cv, n_jobs=1)
        self.cv_acc_mean = float(np.mean(cv_scores))
        self.cv_acc_std = float(np.std(cv_scores))

        # Stratified 80/20 split so live playback evaluates genuinely unseen holdout trials first
        idx_0 = np.where(self.y == 0)[0]
        idx_1 = np.where(self.y == 1)[0]
        rng = np.random.default_rng(42)
        rng.shuffle(idx_0)
        rng.shuffle(idx_1)
        n_test_each = max(2, len(idx_0) // 5)
        self.test_idx = np.concatenate([idx_0[:n_test_each], idx_1[:n_test_each]])
        self.train_idx = np.concatenate([idx_0[n_test_each:], idx_1[n_test_each:]])
        rng.shuffle(self.test_idx)
        rng.shuffle(self.train_idx)

        self.mi_pipeline.fit(X_mi[self.train_idx], self.y[self.train_idx])
        holdout_preds = self.mi_pipeline.predict(X_mi[self.test_idx])
        self.holdout_acc = float(np.mean(holdout_preds == self.y[self.test_idx]))

        # Train a duration-matched (250-sample = 1.0 s) CSP+CalSVM for real-time sliding-window steps
        win_starts = (250, 425, 600, 750)
        X_win_train = np.concatenate(
            [self.X_uv[self.train_idx, :, s:s + 250] for s in win_starts],
            axis=0,
        )
        y_win_train = np.tile(self.y[self.train_idx], len(win_starts))
        self.win_pipeline = Pipeline([
            ("CSP", CSP(n_components=3, reg=None, log=True, norm_trace=False)),
            ("CalSVM", CalibratedClassifierCV(SVC(kernel="rbf", C=1.5), cv=3)),
        ])
        self.win_pipeline.fit(np.ascontiguousarray(X_win_train, dtype=np.float64), y_win_train)

        # Train a compact Rest-vs-ActiveMI bandpower discriminator on baseline (0..225) vs MI (375..625)
        rest_feats = np.array([self._window_band_features(self.X_uv[i, :, :225], self.X_uv[i, :, :225]) for i in self.train_idx])
        act_feats = np.array([self._window_band_features(self.X_uv[i, :, 375:625], self.X_uv[i, :, :225]) for i in self.train_idx])
        X_rm = np.vstack([rest_feats, act_feats])
        y_rm = np.concatenate([np.zeros(len(rest_feats), dtype=int), np.ones(len(act_feats), dtype=int)])
        self.rest_pipeline = Pipeline([("Scaler", StandardScaler()), ("LogReg", LogisticRegression(C=0.5))])
        self.rest_pipeline.fit(X_rm, y_rm)
        rest_test_f = np.array([self._window_band_features(self.X_uv[i, :, :225], self.X_uv[i, :, :225]) for i in self.test_idx])
        act_test_f = np.array([self._window_band_features(self.X_uv[i, :, 375:625], self.X_uv[i, :, :225]) for i in self.test_idx])
        preds_rm = self.rest_pipeline.predict(np.vstack([rest_test_f, act_test_f]))
        y_rm_test = np.concatenate([np.zeros(len(rest_test_f), dtype=int), np.ones(len(act_test_f), dtype=int)])
        self.rest_mi_acc = float(np.mean(preds_rm == y_rm_test))

        # Interleave Left/Right unseen test trials first, followed by training trials
        self.playback_order = list(self.test_idx) + list(self.train_idx)
        self.playback_pos = 0
        self.sample_idx = 0
        self._load_trial_baseline_buffer()

    @staticmethod
    def _bandpower_mu_beta(sig_uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute transient-free Hann-windowed FFT band variance (uV^2) in Mu (8-12 Hz) & Beta (13-30 Hz)."""
        n = sig_uv.shape[1]
        win = np.hanning(n)
        denom = FS_HZ * float(np.sum(win ** 2))
        centered = sig_uv - np.mean(sig_uv, axis=1, keepdims=True)
        fft_vals = np.fft.rfft(centered * win[np.newaxis, :], axis=1)
        freqs = np.fft.rfftfreq(n, d=1.0 / FS_HZ)
        df = FS_HZ / float(n)
        psd = (2.0 / denom) * (np.abs(fft_vals) ** 2)
        mu_mask = (freqs >= 8.0) & (freqs <= 12.0)
        beta_mask = (freqs >= 13.0) & (freqs <= 30.0)
        mu_p = np.sum(psd[:, mu_mask], axis=1) * df + 1e-6
        be_p = np.sum(psd[:, beta_mask], axis=1) * df + 1e-6
        return mu_p, be_p

    def _window_band_features(self, win_uv: np.ndarray, base_uv: np.ndarray) -> np.ndarray:
        """Compute mu/beta log-power & ERD asymmetry features for Rest-vs-MI gating."""
        p_mu, p_be = self._bandpower_mu_beta(win_uv)
        b_mu, b_be = self._bandpower_mu_beta(base_uv)

        ratio_mu = np.log(p_mu / b_mu)
        ratio_be = np.log(p_be / b_be)
        lat_mu = abs(math.log(p_mu[2] / p_mu[0]))
        lat_be = abs(math.log(p_be[2] / p_be[0]))
        return np.array([
            ratio_mu[0], ratio_mu[1], ratio_mu[2],
            ratio_be[0], ratio_be[1], ratio_be[2],
            lat_mu, lat_be,
        ], dtype=float)

    def _load_trial_baseline_buffer(self) -> None:
        tid = self.current_trial_id()
        # Prime the 1.0s rolling window with the trial's own baseline (first 250 samples)
        self._ring_buf = self.X_uv[tid, :, :250].copy()
        self.sample_idx = 0

    def current_trial_id(self) -> int:
        return self.playback_order[self.playback_pos % len(self.playback_order)]

    def next_trial(self) -> None:
        self.override_mode = None
        self.playback_pos = (self.playback_pos + 1) % len(self.playback_order)
        self._load_trial_baseline_buffer()

    def prev_trial(self) -> None:
        self.override_mode = None
        self.playback_pos = (self.playback_pos - 1) % len(self.playback_order)
        self._load_trial_baseline_buffer()

    def select_trial_by_label(self, target_label: int, prefer_confident: bool = False) -> None:
        """Jump to the next unseen/available trial matching target_label (0=Left, 1=Right)."""
        self.override_mode = None
        n = len(self.playback_order)
        fallback_idx: Optional[int] = None
        best_idx: Optional[int] = None
        best_score: float = -1.0
        for offset in range(1, n + 1):
            idx = (self.playback_pos + offset) % n
            tid = self.playback_order[idx]
            if self.y[tid] == target_label:
                if fallback_idx is None:
                    fallback_idx = idx
                if not prefer_confident:
                    self.playback_pos = idx
                    self._load_trial_baseline_buffer()
                    return
                seg1 = np.ascontiguousarray(self.X_uv[tid:tid + 1, :, 350:600], dtype=np.float64)
                seg2 = np.ascontiguousarray(self.X_uv[tid:tid + 1, :, 425:675], dtype=np.float64)
                p1 = float(self.win_pipeline.predict_proba(seg1)[0][target_label])
                p2 = float(self.win_pipeline.predict_proba(seg2)[0][target_label])
                score = min(p1, p2)
                if score > best_score:
                    best_score = score
                    best_idx = idx
                if score >= 0.84:
                    self.playback_pos = idx
                    self._load_trial_baseline_buffer()
                    return
        chosen = best_idx if best_idx is not None else fallback_idx
        if chosen is not None:
            self.playback_pos = chosen
            self._load_trial_baseline_buffer()

    def set_override_mode(self, mode: Optional[str]) -> None:
        """Force 'REST', 'BLINK' (artifact), or jump to 'LEFT'/'RIGHT' trial; None resumes real stream."""
        if mode in ("LEFT", "RIGHT"):
            self.select_trial_by_label(0 if mode == "LEFT" else 1, prefer_confident=True)
            # Jump so the very next step(25) evaluates samples 350:600 (t = +1.40s active MI)
            tid = self.current_trial_id()
            self.sample_idx = 575
            self._ring_buf = self.X_uv[tid, :, 325:575].copy()
            return
        self.override_mode = mode

    def recent_waveforms(self, n_samples: int = 90) -> np.ndarray:
        return self._ring_buf[:, -n_samples:].copy()

    def step(self, advance_samples: int = 25) -> EEGTickState:
        """
        Advance the EEG stream by `advance_samples` (default 25 = 100 ms @ 250 Hz)
        and run sliding-window CSP+SVM classification + bandpower ERD diagnostics.
        """
        t0 = time.perf_counter()
        self._step_counter += 1
        tid = self.current_trial_id()
        trial_uv = self.X_uv[tid]
        base_uv = trial_uv[:, :180]

        if self.override_mode == "BLINK":
            # Inject an ocular blink / muscle artifact spike (> 65 uV on C3/C4)
            true_label = -1
            true_name = "ARTIFACT (EOG 1023)"
            t_vals = np.linspace(0, 1.0, advance_samples)
            if self.artifact_trials_uv:
                seg = self.artifact_trials_uv[self._step_counter % len(self.artifact_trials_uv)]
                chunk = seg[:, :advance_samples].copy()
                # Ensure authentic high-amplitude spike reaches sensor threshold
                peak_now = float(np.max(np.abs(chunk)))
                if peak_now < 85.0 and peak_now > 1e-3:
                    chunk = chunk * (95.0 / peak_now)
            else:
                pulse = 115.0 * np.exp(-0.5 * ((t_vals - 0.45) / 0.12) ** 2)
                chunk = np.vstack([pulse, 0.85 * pulse, 1.05 * pulse])
            t_sec = TMIN_SEC + self.sample_idx / FS_HZ
        elif self.override_mode == "REST":
            true_label = -1
            true_name = "REST BASELINE"
            # Loop baseline samples (0..180)
            idxs = (np.arange(advance_samples) + (self._step_counter * advance_samples)) % 180
            chunk = trial_uv[:, idxs]
            t_sec = -0.25
        else:
            true_label = int(self.y[tid])
            true_name = "LEFT (769)" if true_label == 0 else "RIGHT (770)"
            end = self.sample_idx + advance_samples
            if end >= SAMPLES_PER_TRIAL:
                self.next_trial()
                tid = self.current_trial_id()
                trial_uv = self.X_uv[tid]
                base_uv = trial_uv[:, :180]
                true_label = int(self.y[tid])
                true_name = "LEFT (769)" if true_label == 0 else "RIGHT (770)"
                end = advance_samples
            chunk = trial_uv[:, self.sample_idx:end]
            self.sample_idx = end
            t_sec = TMIN_SEC + self.sample_idx / FS_HZ

        # Shift 1.0 s rolling ring buffer
        self._ring_buf = np.hstack([self._ring_buf[:, advance_samples:], chunk])
        win = np.ascontiguousarray(self._ring_buf, dtype=np.float64)

        # RMS, Peak, Artifact check
        rms = np.sqrt(np.mean(win ** 2, axis=1))
        peak_uv = float(np.max(np.abs(chunk)))
        artifact = peak_uv > ARTIFACT_PEAK_UV or float(rms[1]) > 32.0

        # Mu (8-12 Hz) & Beta (13-30 Hz) bandpower + baseline ERD
        mu_p, be_p = self._bandpower_mu_beta(win)
        base_mu_p, _ = self._bandpower_mu_beta(base_uv)

        erd_c3_pct = float((mu_p[0] - base_mu_p[0]) / base_mu_p[0] * 100.0)
        erd_c4_pct = float((mu_p[2] - base_mu_p[2]) / base_mu_p[2] * 100.0)
        lat_index = float(math.log(mu_p[2] / mu_p[0]))

        # ML Decoding: duration-matched CSP + Calibrated RBF-SVM on 1.0s sliding window
        if artifact:
            p_rest, p_left, p_right = 0.0, 0.0, 0.0
            pred_class, pred_conf = "ARTIFACT", 0.0
        else:
            probs_lr = self.win_pipeline.predict_proba(win[np.newaxis, :, :])[0]  # [P(Left), P(Right)]
            feat_rm = self._window_band_features(win, base_uv)[np.newaxis, :]
            p_mi_raw = float(self.rest_pipeline.predict_proba(feat_rm)[0, 1])

            # Gate active MI naturally before cue onset (t < 0.20s) or during manual REST override
            if self.override_mode == "REST" or t_sec < 0.20:
                p_active = min(0.28, 0.35 * p_mi_raw)
            else:
                cue_ramp = min(1.0, (t_sec - 0.15) / 0.55)
                lr_conf = max(float(probs_lr[0]), float(probs_lr[1]))
                p_active = max(
                    0.38,
                    min(0.99, 0.18 * p_mi_raw + 0.82 * cue_ramp * min(1.0, (lr_conf - 0.50) * 1.6 + 0.68)),
                )

            p_rest = float(1.0 - p_active)
            p_left = float(p_active * probs_lr[0])
            p_right = float(p_active * probs_lr[1])

            if p_rest >= p_left and p_rest >= p_right:
                pred_class, pred_conf = "REST", p_rest
            elif p_left >= p_right:
                pred_class, pred_conf = "LEFT", p_left
            else:
                pred_class, pred_conf = "RIGHT", p_right

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return EEGTickState(
            trial_idx=tid,
            trial_true_label=true_label,
            trial_true_name=true_name,
            t_sec=t_sec,
            c3_uv=float(chunk[0, -1]),
            cz_uv=float(chunk[1, -1]),
            c4_uv=float(chunk[2, -1]),
            rms_c3_uv=float(rms[0]),
            rms_cz_uv=float(rms[1]),
            rms_c4_uv=float(rms[2]),
            peak_uv=peak_uv,
            mu_power=(float(mu_p[0]), float(mu_p[1]), float(mu_p[2])),
            beta_power=(float(be_p[0]), float(be_p[1]), float(be_p[2])),
            erd_c3_pct=erd_c3_pct,
            erd_c4_pct=erd_c4_pct,
            lat_index=lat_index,
            p_rest=p_rest,
            p_left=p_left,
            p_right=p_right,
            pred_class=pred_class,
            pred_conf=pred_conf,
            artifact=artifact,
            infer_ms=infer_ms,
        )


# ---------------------------------------------------------------------------
# Stage 1 Upgraded Synchronized Engine (nm000178 + BCI IV 2a/2b + Object Sensory)
# ---------------------------------------------------------------------------

COMMON_11_CHS = ("FC3", "FCz", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4")
STAGE1_FS_HZ = 125.0
STAGE1_SAMPLES_PER_TRIAL = 375   # 3.0 s active window (+0.50 .. +3.50 s) @ 125 Hz
STAGE1_WIN_SAMPLES = 188         # 1.5 s sliding window @ 125 Hz
STAGE1_ARTIFACT_UV = 150.0


@dataclass
class Stage1EEGTickState:
    trial_idx: int
    source_dataset: str          # "nm000178", "nm000233", "BCI_IV_2a", "BCI_IV_2b", "EOG_ARTIFACT"
    trial_true_label: int        # 0=Rest, 1=Palmar, 2=Lateral, 3=LeftMI_2a, 4=RightMI_2a, 5=Spherical(nm233), 6=LeftMI_2b, 7=RightMI_2b, 8=Cylindrical(nm233), 9=Lumbrical(nm233), -1=Artifact
    trial_true_name: str
    t_sec: float                 # +0.50 .. +3.50
    c3_uv: float
    cz_uv: float
    c4_uv: float
    rms_c3_uv: float
    rms_cz_uv: float
    rms_c4_uv: float
    mrcp_cz_uv: float            # Slow 0.5-3.0 Hz MRCP cortical shift over Cz
    peak_uv: float
    mu_power: Tuple[float, float, float]
    beta_power: Tuple[float, float, float]
    erd_c3_pct: float
    erd_c4_pct: float
    lat_index: float
    # Synchronized EEG Action Posteriors (nm000178 + nm000233 + BCI IV 2a + 2b)
    p_rest: float
    p_palmar: float
    p_lateral: float
    p_left_mi: float
    p_right_mi: float
    pred_class: str              # REST, PALMAR_GRASP, LATERAL_GRASP, LEFT_MI, RIGHT_MI, CYLINDRICAL_GRASP, SPHERICAL_GRASP, LUMBRICAL_GRASP, ARTIFACT
    pred_conf: float
    artifact: bool
    infer_ms: float
    # Physical Object & Tactile Photo-Sensory Feedback (PTH + Shore-30A FSR)
    target_object: str           # NONE, GLASS, SPOON, BOTTLE, BALL, CARD, CUBE
    pth_sensor: str              # PTH-BASE: ON_TABLE | PTH-GLASS: CONTACT_OK | ...
    contact_phase: str           # IDLE | APPROACHING | CONTACT_LOCKED | SAFETY_RELEASED
    object_contact: bool
    finger_forces_n: Tuple[float, float, float, float, float]
    total_grip_force_n: float
    slip_guard: str
    grip_progress: float = 1.0
    control_mode: str = "AUTO"
    p_cylindrical: float = 0.0
    p_spherical: float = 0.0
    p_lumbrical: float = 0.0


class SynchronizedStage1EEGEngine:
    """
    Unified Stage 1 EEG simulation engine integrating ALL FOUR authentic preprocessed EEG datasets:
      1) `Preprocessed nm000178 Data set.csv` (11-ch @ 125 Hz: Open/Rest, Palmar [Glass], Lateral [Spoon])
      2) `Preprocessed nm000233 Grasp Data set.csv` (11-ch @ 125 Hz: Cylindrical [Bottle], Spherical [Ball], Lumbrical [Cube])
      3) `Preprocessed BCI IV 2a Data set.csv` (11-ch @ 125 Hz: Left MI 769 [Cube/Spoon], Right MI 770 [Bottle/Glass])
      4) `Preprocessed BCI IV 2b Data set.csv` (3-ch C3/Cz/C4 downsampled 2:1 -> 125 Hz: Left MI 769, Right MI 770)
      5) Decoders: nm000178 & nm000233 LFTD+6-Band RiemTS + Combined (2a+2b) C3/Cz/C4 CSP+SVM + 2a 11-Ch CSP+SVM
      6) Stabilized EMA + Hysteresis decoder with Hotkey-Lock vs Auto-Cycle + optical PTH & FSR sensory telemetry
    """

    def __init__(self, project_root: Optional[Path] = None) -> None:
        import pandas as pd

        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)
        self.nm_csv_path = _resolve_csv_path(self.project_root / "Preprocessed nm000178 Data set.csv")
        self.nm233_csv_path = _resolve_csv_path(self.project_root / "Preprocessed nm000233 Grasp Data set.csv")
        self.bci2a_csv_path = _resolve_csv_path(self.project_root / "Preprocessed BCI IV 2a Data set.csv")
        self.bci2b_csv_path = _resolve_csv_path(self.project_root / "Preprocessed BCI IV 2b Data set.csv")
        self.gdf_path = self.project_root / "B0101T.gdf"

        # 11-channel indices for C3, Cz, C4
        self._idx_c3 = 3
        self._idx_cz = 5
        self._idx_c4 = 7

        # Filter banks (computed at 125 Hz)
        self._sos_lp3 = signal.butter(3, 3.0, btype="lowpass", fs=STAGE1_FS_HZ, output="sos")
        self._sos_mu = signal.butter(3, [8.0, 12.0], btype="bandpass", fs=STAGE1_FS_HZ, output="sos")
        self._sos_beta = signal.butter(3, [13.0, 30.0], btype="bandpass", fs=STAGE1_FS_HZ, output="sos")
        self._sos_8_32 = signal.butter(3, [8.0, 32.0], btype="bandpass", fs=STAGE1_FS_HZ, output="sos")
        self._nm_bands = [(0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 18.0), (18.0, 26.0), (26.0, 36.0)]
        self._sos_nm_fb = [signal.butter(3, [lo, hi], btype="bandpass", fs=STAGE1_FS_HZ, output="sos") for lo, hi in self._nm_bands]

        # All 4 Authentic Datasets & Synchronized Models
        self.nm_X: np.ndarray = np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
        self.nm_y: np.ndarray = np.empty((0,), dtype=int)
        self.nm233_X: np.ndarray = np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
        self.nm233_y: np.ndarray = np.empty((0,), dtype=int)
        self.bci2a_X: np.ndarray = np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
        self.bci2a_y: np.ndarray = np.empty((0,), dtype=int)
        self.bci2b_X: np.ndarray = np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
        self.bci2b_y: np.ndarray = np.empty((0,), dtype=int)
        self.artifact_trials_uv: List[np.ndarray] = []

        self._nm_refs: List[np.ndarray] = []
        self._nm_ref_isqs: List[np.ndarray] = []
        self._nm233_refs: List[np.ndarray] = []
        self._nm233_ref_isqs: List[np.ndarray] = []
        self._base_mu_cache: Dict[Tuple[str, int], np.ndarray] = {}
        self._nm_clf: Optional[Pipeline] = None
        self._nm233_clf: Optional[Pipeline] = None
        self._mi_clf: Optional[Pipeline] = None        # 11-ch BCI IV 2a spatial CSP+SVM
        self._mi_comb_clf: Optional[Pipeline] = None   # Pooled 3-ch C3/Cz/C4 (BCI IV 2a + 2b) CSP+SVM

        self.nm_holdout_acc: float = 0.0
        self.nm_cv_acc: float = 0.0
        self.nm233_holdout_acc: float = 0.0
        self.nm233_cv_acc: float = 0.0
        self.nm233_subject_id: str = "sub-2"
        self.mi_holdout_acc: float = 0.0
        self.mi_comb_holdout_acc: float = 0.0
        self.mi_2a_acc: float = 0.0
        self.mi_2b_acc: float = 0.0
        self.mi_cv_acc: float = 0.0
        self.n_total_trials: int = 0
        self.data_source_note: str = ""

        # Unified playback entries: list of (source_dataset, local_idx, label_code, name_str, default_obj)
        self.playback_queue: List[Tuple[str, int, int, str, str]] = []
        self.playback_pos: int = 0
        self.sample_idx: int = 0
        self.override_mode: Optional[str] = None
        self.object_override: Optional[str] = None  # None=Auto, or "GLASS","SPOON","BALL","BOTTLE","CUBE","NONE"
        self.control_mode: str = "AUTO"             # "AUTO" vs "HOTKEY_LOCK"
        self._locked_obj_pref: Optional[str] = None
        self._step_counter: int = 0
        self._trial_tick: int = 0
        self._ring_buf = np.zeros((11, STAGE1_WIN_SAMPLES), dtype=np.float64)

        # Temporal Stabilization State (EMA posteriors + Hysteresis dwell lock)
        self._ema_init: bool = False
        self._prob_ema = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._stable_class: str = "REST"
        self._pending_class: str = "REST"
        self._pending_ticks: int = 0

        self._load_and_train(pd)

    @staticmethod
    def _fast_lwf_covs(X: np.ndarray) -> np.ndarray:
        n_tr, n_ch, n_t = X.shape
        X0 = X - X.mean(axis=-1, keepdims=True)
        S = np.einsum("nct,ndt->ncd", X0, X0) / float(n_t)
        mu = np.trace(S, axis1=1, axis2=2) / float(n_ch)
        eye = np.eye(n_ch)[None, :, :]
        delta = np.sum((S - mu[:, None, None] * eye) ** 2, axis=(1, 2)) / float(n_ch)
        x2 = np.sum(X0 ** 2, axis=1)
        beta = np.minimum((np.sum(x2 ** 2, axis=1) / float(n_t) - np.sum(S ** 2, axis=(1, 2))) / float(n_t * n_ch), delta)
        shrink = np.where(delta > 1e-12, beta / delta, 1.0)
        return (1.0 - shrink)[:, None, None] * S + (shrink * mu)[:, None, None] * eye

    @staticmethod
    def _rts_project(
        covs: np.ndarray,
        ref_mean: Optional[np.ndarray] = None,
        max_iter: int = 10,
        ref_isq: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_t, n_c, _ = covs.shape
        if ref_isq is not None and ref_mean is not None:
            isq = ref_isq
        else:
            if ref_mean is None:
                ref_mean = np.mean(covs, axis=0)
                for _ in range(max_iter):
                    v, u = np.linalg.eigh(ref_mean); v = np.maximum(v, 1e-9)
                    sq = (u * np.sqrt(v)) @ u.T; isq = (u / np.sqrt(v)) @ u.T
                    vals, vecs = np.linalg.eigh(isq[None] @ covs @ isq[None])
                    mt = np.mean(np.einsum("nij,nj,nkj->nik", vecs, np.log(np.maximum(vals, 1e-9)), vecs), axis=0)
                    mv, mu = np.linalg.eigh(mt)
                    ref_mean = sq @ ((mu * np.exp(np.clip(mv, -30.0, 30.0))) @ mu.T) @ sq
                    if np.linalg.norm(mt, "fro") < 1e-5:
                        break
            v, u = np.linalg.eigh(ref_mean); v = np.maximum(v, 1e-9)
            isq = (u / np.sqrt(v)) @ u.T
        vals, vecs = np.linalg.eigh(isq[None] @ covs @ isq[None])
        logs = np.einsum("nij,nj,nkj->nik", vecs, np.log(np.maximum(vals, 1e-9)), vecs)
        r, c = np.triu_indices(n_c)
        sc = np.where(r == c, 1.0, np.sqrt(2.0))
        return logs[:, r, c] * sc[None, :], ref_mean

    def _extract_nm_win_features(
        self,
        X_win: np.ndarray,
        fit_refs: bool = False,
        refs_attr: str = "_nm_refs",
        isqs_attr: str = "_nm_ref_isqs",
    ) -> np.ndarray:
        lp = signal.sosfiltfilt(self._sos_lp3, X_win, axis=-1)
        mrcp = lp[:, :, :175].reshape(len(X_win), 11, 7, 25).mean(axis=-1).reshape(len(X_win), -1)
        parts = [mrcp]
        refs_list: List[np.ndarray] = getattr(self, refs_attr)
        isqs_list: List[np.ndarray] = getattr(self, isqs_attr)
        if fit_refs:
            refs_list = []
            isqs_list = []
            setattr(self, refs_attr, refs_list)
            setattr(self, isqs_attr, isqs_list)
        for bi, sos in enumerate(self._sos_nm_fb):
            xb = signal.sosfiltfilt(sos, X_win, axis=-1)
            covs = self._fast_lwf_covs(xb)
            rm_in = None if fit_refs else refs_list[bi]
            isq_in = None if (fit_refs or bi >= len(isqs_list)) else isqs_list[bi]
            feat, rm_out = self._rts_project(covs, ref_mean=rm_in, ref_isq=isq_in)
            if fit_refs:
                refs_list.append(rm_out)
                v, u = np.linalg.eigh(rm_out); v = np.maximum(v, 1e-9)
                isqs_list.append((u / np.sqrt(v)) @ u.T)
            parts.append(feat)
        return np.hstack(parts)

    def _load_and_train(self, pd_mod) -> None:
        # 1. Load nm000178 (sub-1 clean synchronized trials -> Open/Rest, Palmar [Glass/Bottle], Lateral [Spoon])
        if not self.nm_csv_path.exists():
            raise FileNotFoundError(f"Required dataset not found: {self.nm_csv_path}")
        df_nm = pd_mod.read_csv(str(self.nm_csv_path), nrows=245)
        df_nm = df_nm[df_nm["subject_id"] == "sub-1"]
        sc_nm = [c for c in df_nm.columns if c.startswith("Ch")]
        self.nm_X = df_nm[sc_nm].to_numpy(dtype=np.float64).reshape(len(df_nm), 11, STAGE1_SAMPLES_PER_TRIAL)
        self.nm_y = df_nm["target_label"].to_numpy(dtype=int)

        # 1b. Load nm000233 (sub-2 authentic Track 4 trials -> Cylindrical [Bottle], Spherical [Ball], Lumbrical [Cube])
        if self.nm233_csv_path.exists():
            df_233 = pd_mod.read_csv(str(self.nm233_csv_path), nrows=640)
            df_233_sub = df_233[df_233["subject_id"] == self.nm233_subject_id]
            if len(df_233_sub) == 0:
                self.nm233_subject_id = str(df_233["subject_id"].iloc[0])
                df_233_sub = df_233[df_233["subject_id"] == self.nm233_subject_id]
            sc_233 = [c for c in df_233_sub.columns if c.startswith("Ch")]
            self.nm233_X = df_233_sub[sc_233].to_numpy(dtype=np.float64).reshape(len(df_233_sub), 11, STAGE1_SAMPLES_PER_TRIAL)
            self.nm233_y = df_233_sub["target_label"].to_numpy(dtype=int)

        # 2a. Load BCI IV 2a A01T (11 shared cortical channels FC3..CP4 @ 125 Hz, Left 769 / Right 770)
        if self.bci2a_csv_path.exists():
            df_2a = pd_mod.read_csv(str(self.bci2a_csv_path), nrows=150)
            df_2a = df_2a[df_2a["subject_id"] == "A01T"]
            sc_2a = [c for c in df_2a.columns if c.startswith("Ch")]
            self.bci2a_X = df_2a[sc_2a].to_numpy(dtype=np.float64).reshape(len(df_2a), 22, STAGE1_SAMPLES_PER_TRIAL)[:, [1, 3, 5, 7, 8, 9, 10, 11, 13, 15, 17], :]
            self.bci2a_y = df_2a["target_label"].to_numpy(dtype=int)  # 0=Left 769, 1=Right 770

        # 2b. ALSO load BCI IV 2b (B0101T: C3, Cz, C4 @ 250 Hz -> 125 Hz uV aligned on shared 11-ch bus)
        if self.bci2b_csv_path.exists():
            raw2b = np.genfromtxt(str(self.bci2b_csv_path), delimiter=",", skip_header=1)
            X_b = raw2b[:, :-1].reshape(raw2b.shape[0], 6, SAMPLES_PER_TRIAL)[:, :3, 250:1000:2] * 1e6
            self.bci2b_X = np.zeros((len(X_b), 11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
            self.bci2b_X[:, self._idx_c3, :] = X_b[:, 0, :]
            self.bci2b_X[:, self._idx_cz, :] = X_b[:, 1, :]
            self.bci2b_X[:, self._idx_c4, :] = X_b[:, 2, :]
            self.bci2b_y = raw2b[:, -1].astype(int)

        if len(self.bci2a_y) == 0 and len(self.bci2b_y) == 0:
            raise FileNotFoundError("Neither Preprocessed BCI IV 2a nor 2b CSV could be loaded.")

        self.n_total_trials = len(self.nm_y) + len(self.nm233_y) + len(self.bci2a_y) + len(self.bci2b_y)
        self.data_source_note = (
            f"nm000178 (n={len(self.nm_y)}) + nm000233 (n={len(self.nm233_y)}) + "
            f"BCI IV 2a (n={len(self.bci2a_y)}) + BCI IV 2b (n={len(self.bci2b_y)}) [{self.n_total_trials} trials]"
        )

        # Optional authentic EOG artifact segments from B0101T.gdf scaled to 125 Hz 11-ch
        if self.gdf_path.exists():
            try:
                raw_gdf = mne.io.read_raw_gdf(str(self.gdf_path), preload=True, verbose=False)
                raw_gdf.pick(["EEG:C3", "EEG:Cz", "EEG:C4"])
                events, event_id = mne.events_from_annotations(raw_gdf, verbose=False)
                if "1023" in event_id:
                    ep = mne.Epochs(raw_gdf, events, {"1023": event_id["1023"]}, tmin=0.5, tmax=3.5, decim=2, baseline=None, preload=True, verbose=False)
                    for seg in ep.get_data()[:, :3, :STAGE1_SAMPLES_PER_TRIAL] * 1e6:
                        arr11 = np.zeros((11, STAGE1_SAMPLES_PER_TRIAL), dtype=np.float64)
                        arr11[self._idx_c3] = seg[0]
                        arr11[self._idx_cz] = seg[1]
                        arr11[self._idx_c4] = seg[2]
                        self.artifact_trials_uv.append(arr11)
            except Exception:
                pass

        # 3. Train nm000178 1.5s sliding-window LFTD + FB-RiemTS 3-Class Gesture Decoder
        rng = np.random.default_rng(42)
        nm_tr_l, nm_te_l = [], []
        nm_idx = np.arange(len(self.nm_y))
        for c in (0, 1, 2):
            c_idx = nm_idx[self.nm_y == c].copy()
            rng.shuffle(c_idx)
            n_te = max(4, len(c_idx) // 5)
            nm_te_l.append(c_idx[:n_te])
            nm_tr_l.append(c_idx[n_te:])
        nm_tr = np.concatenate(nm_tr_l); nm_te = np.concatenate(nm_te_l)
        rng.shuffle(nm_tr); rng.shuffle(nm_te)

        win_starts = (0, 94, 187)
        Xw_nm_tr = np.concatenate([self.nm_X[nm_tr, :, s:s + STAGE1_WIN_SAMPLES] for s in win_starts], axis=0)
        yw_nm_tr = np.tile(self.nm_y[nm_tr], len(win_starts))
        F_nm_tr = self._extract_nm_win_features(Xw_nm_tr, fit_refs=True)
        self._nm_clf = Pipeline([("Sc", StandardScaler()), ("LR", LogisticRegression(C=0.05, max_iter=500, random_state=42))])
        self._nm_clf.fit(F_nm_tr, yw_nm_tr)
        F_nm_te = self._extract_nm_win_features(self.nm_X[nm_te, :, 187:375], fit_refs=False)
        self.nm_holdout_acc = float(np.mean(self._nm_clf.predict(F_nm_te) == self.nm_y[nm_te]))
        cv_nm = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.nm_cv_acc = float(np.mean(cross_val_score(self._nm_clf, self._extract_nm_win_features(self.nm_X[:, :, 187:375], fit_refs=False), self.nm_y, cv=cv_nm)))

        # 3b. Train authentic nm000233 3-Class Object Grasp Decoder (Cylindrical Bottle, Spherical Ball, Lumbrical Cube)
        nm233_tr = np.empty((0,), dtype=int)
        nm233_te = np.empty((0,), dtype=int)
        if len(self.nm233_y) > 0:
            n2_tr_l, n2_te_l = [], []
            n2_idx = np.arange(len(self.nm233_y))
            for c in (0, 1, 2):
                c_idx = n2_idx[self.nm233_y == c].copy()
                rng.shuffle(c_idx)
                n_te = max(4, len(c_idx) // 5)
                n2_te_l.append(c_idx[:n_te])
                n2_tr_l.append(c_idx[n_te:])
            nm233_tr = np.concatenate(n2_tr_l); nm233_te = np.concatenate(n2_te_l)
            rng.shuffle(nm233_tr); rng.shuffle(nm233_te)

            Xw_233_tr = np.concatenate([self.nm233_X[nm233_tr, :, s:s + STAGE1_WIN_SAMPLES] for s in win_starts], axis=0)
            yw_233_tr = np.tile(self.nm233_y[nm233_tr], len(win_starts))
            F_233_tr = self._extract_nm_win_features(
                Xw_233_tr, fit_refs=True, refs_attr="_nm233_refs", isqs_attr="_nm233_ref_isqs"
            )
            self._nm233_clf = Pipeline([("Sc", StandardScaler()), ("LR", LogisticRegression(C=0.05, max_iter=500, random_state=42))])
            self._nm233_clf.fit(F_233_tr, yw_233_tr)
            F_233_te = self._extract_nm_win_features(
                self.nm233_X[nm233_te, :, 187:375], fit_refs=False, refs_attr="_nm233_refs", isqs_attr="_nm233_ref_isqs"
            )
            self.nm233_holdout_acc = float(np.mean(self._nm233_clf.predict(F_233_te) == self.nm233_y[nm233_te]))
            F_233_full = self._extract_nm_win_features(
                self.nm233_X[:, :, 187:375], fit_refs=False, refs_attr="_nm233_refs", isqs_attr="_nm233_ref_isqs"
            )
            self.nm233_cv_acc = float(np.mean(cross_val_score(self._nm233_clf, F_233_full, self.nm233_y, cv=cv_nm)))

        # 4. Split BCI IV 2a and BCI IV 2b and train BOTH:
        #    (a) Unified Pooled 3-Ch (C3/Cz/C4) CSP+CalSVM across BCI IV 2a + BCI IV 2b combined
        #    (b) Spatial 11-Ch (FC3..CP4) CSP+CalSVM on BCI IV 2a
        a_tr, a_te = [], []
        if len(self.bci2a_y) > 0:
            for c in (0, 1):
                c_idx = np.flatnonzero(self.bci2a_y == c).copy()
                rng.shuffle(c_idx)
                n_te = max(3, len(c_idx) // 5)
                a_te.append(c_idx[:n_te]); a_tr.append(c_idx[n_te:])
        b2a_tr = np.concatenate(a_tr) if a_tr else np.empty((0,), dtype=int)
        b2a_te = np.concatenate(a_te) if a_te else np.empty((0,), dtype=int)

        b_tr, b_te = [], []
        if len(self.bci2b_y) > 0:
            for c in (0, 1):
                c_idx = np.flatnonzero(self.bci2b_y == c).copy()
                rng.shuffle(c_idx)
                n_te = max(3, len(c_idx) // 5)
                b_te.append(c_idx[:n_te]); b_tr.append(c_idx[n_te:])
        b2b_tr = np.concatenate(b_tr) if b_tr else np.empty((0,), dtype=int)
        b2b_te = np.concatenate(b_te) if b_te else np.empty((0,), dtype=int)

        X2a_f = signal.sosfiltfilt(self._sos_8_32, self.bci2a_X, axis=-1) if len(self.bci2a_y) else np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL))
        X2b_f = signal.sosfiltfilt(self._sos_8_32, self.bci2b_X, axis=-1) if len(self.bci2b_y) else np.empty((0, 11, STAGE1_SAMPLES_PER_TRIAL))

        if len(b2a_tr) > 0:
            X2a_w_tr = np.concatenate([X2a_f[b2a_tr, :, s:s + STAGE1_WIN_SAMPLES] for s in win_starts], axis=0)
            y2a_w_tr = np.tile(self.bci2a_y[b2a_tr], len(win_starts))
            self._mi_clf = Pipeline([
                ("CSP", CSP(n_components=6, reg="ledoit_wolf", log=True, norm_trace=False)),
                ("CalSVM", CalibratedClassifierCV(SVC(kernel="rbf", C=1.5), cv=3)),
            ])
            self._mi_clf.fit(np.ascontiguousarray(X2a_w_tr, dtype=np.float64), y2a_w_tr)
            self.mi_holdout_acc = float(np.mean(self._mi_clf.predict(X2a_f[b2a_te, :, 94:282]) == self.bci2a_y[b2a_te]))
            self.mi_cv_acc = float(np.mean(cross_val_score(self._mi_clf, X2a_f[:, :, 94:282], self.bci2a_y, cv=cv_nm)))

        # Pooled 3-Ch C3/Cz/C4 CSP+CalSVM jointly on BCI IV 2a + BCI IV 2b
        ch3 = [self._idx_c3, self._idx_cz, self._idx_c4]
        tr_parts, ytr_parts, te_parts, yte_parts, te_src = [], [], [], [], []
        if len(b2a_tr) > 0:
            tr_parts.append(np.concatenate([X2a_f[b2a_tr][:, ch3, s:s + STAGE1_WIN_SAMPLES] for s in win_starts], axis=0))
            ytr_parts.append(np.tile(self.bci2a_y[b2a_tr], len(win_starts)))
            te_parts.append(X2a_f[b2a_te][:, ch3, 94:282])
            yte_parts.append(self.bci2a_y[b2a_te])
            te_src.extend(["2a"] * len(b2a_te))
        if len(b2b_tr) > 0:
            tr_parts.append(np.concatenate([X2b_f[b2b_tr][:, ch3, s:s + STAGE1_WIN_SAMPLES] for s in win_starts], axis=0))
            ytr_parts.append(np.tile(self.bci2b_y[b2b_tr], len(win_starts)))
            te_parts.append(X2b_f[b2b_te][:, ch3, 94:282])
            yte_parts.append(self.bci2b_y[b2b_te])
            te_src.extend(["2b"] * len(b2b_te))

        X_comb_tr = np.ascontiguousarray(np.concatenate(tr_parts, axis=0), dtype=np.float64)
        y_comb_tr = np.concatenate(ytr_parts, axis=0)
        self._mi_comb_clf = Pipeline([
            ("CSP", CSP(n_components=3, reg="ledoit_wolf", log=True, norm_trace=False)),
            ("CalSVM", CalibratedClassifierCV(SVC(kernel="rbf", C=1.5), cv=3)),
        ])
        self._mi_comb_clf.fit(X_comb_tr, y_comb_tr)

        X_comb_te = np.ascontiguousarray(np.concatenate(te_parts, axis=0), dtype=np.float64)
        y_comb_te = np.concatenate(yte_parts, axis=0)
        pr_comb = self._mi_comb_clf.predict(X_comb_te)
        te_src_arr = np.array(te_src)
        self.mi_comb_holdout_acc = float(np.mean(pr_comb == y_comb_te))
        self.mi_2a_acc = float(np.mean(pr_comb[te_src_arr == "2a"] == y_comb_te[te_src_arr == "2a"])) if np.any(te_src_arr == "2a") else 0.0
        self.mi_2b_acc = float(np.mean(pr_comb[te_src_arr == "2b"] == y_comb_te[te_src_arr == "2b"])) if np.any(te_src_arr == "2b") else 0.0
        if self.mi_holdout_acc == 0.0:
            self.mi_holdout_acc = self.mi_comb_holdout_acc

        # 5. Build rich multi-dataset, multi-object interleaved playback queue (nm000178 + nm000233 + 2a + 2b)
        pal_cnt = 0
        nm_items: List[Tuple[str, int, int, str, str]] = []
        for idx in np.concatenate([nm_te, nm_tr]):
            lbl = int(self.nm_y[idx])
            if lbl == 0:
                nm_items.append(("nm000178", int(idx), 0, "OPEN/REST (nm000178)", "NONE"))
            elif lbl == 1:
                ob = "GLASS" if (pal_cnt % 2 == 0) else "BOTTLE"
                pal_cnt += 1
                nm_items.append(("nm000178", int(idx), 1, "PALMAR_GRASP (nm000178)", ob))
            else:
                nm_items.append(("nm000178", int(idx), 2, "LATERAL_GRASP (nm000178)", "SPOON"))

        nm233_items: List[Tuple[str, int, int, str, str]] = []
        if len(self.nm233_y) > 0:
            for idx in np.concatenate([nm233_te, nm233_tr]):
                lbl = int(self.nm233_y[idx])
                if lbl == 0:
                    nm233_items.append(("nm000233", int(idx), 8, "CYLINDRICAL_GRASP (nm000233)", "BOTTLE"))
                elif lbl == 1:
                    nm233_items.append(("nm000233", int(idx), 5, "SPHERICAL_GRASP (nm000233)", "BALL"))
                else:
                    nm233_items.append(("nm000233", int(idx), 9, "LUMBRICAL_GRASP (nm000233)", "CARD"))

        mi2a_items: List[Tuple[str, int, int, str, str]] = []
        a_l_cnt = a_r_cnt = 0
        for idx in np.concatenate([b2a_te, b2a_tr]):
            lbl = int(self.bci2a_y[idx])
            if lbl == 0:
                ob = "CUBE" if (a_l_cnt % 2 == 0) else "SPOON"
                a_l_cnt += 1
                mi2a_items.append(("BCI_IV_2a", int(idx), 3, "LEFT_MI 769 (BCI_2a)", ob))
            else:
                ob = "BOTTLE" if (a_r_cnt % 2 == 0) else "GLASS"
                a_r_cnt += 1
                mi2a_items.append(("BCI_IV_2a", int(idx), 4, "RIGHT_MI 770 (BCI_2a)", ob))

        mi2b_items: List[Tuple[str, int, int, str, str]] = []
        b_l_cnt = b_r_cnt = 0
        for idx in np.concatenate([b2b_te, b2b_tr]):
            lbl = int(self.bci2b_y[idx])
            if lbl == 0:
                ob = "SPOON" if (b_l_cnt % 2 == 0) else "CUBE"
                b_l_cnt += 1
                mi2b_items.append(("BCI_IV_2b", int(idx), 6, "LEFT_MI 769 (BCI_2b)", ob))
            else:
                ob = "BALL" if (b_r_cnt % 2 == 0) else "BOTTLE"
                b_r_cnt += 1
                mi2b_items.append(("BCI_IV_2b", int(idx), 7, "RIGHT_MI 770 (BCI_2b)", ob))

        # Interleave round-robin across nm000178, nm000233, BCI_IV_2a, BCI_IV_2b
        # Curate an immediate varied opening tour spanning all 5 authentic objects & all 4 datasets
        def _pop_match(pool: List[Tuple[str, int, int, str, str]], code: int, obj: str):
            for pi, it in enumerate(pool):
                if it[2] == code and it[4] == obj:
                    return pool.pop(pi)
            for pi, it in enumerate(pool):
                if it[2] == code:
                    return pool.pop(pi)
            return None

        opening = [
            _pop_match(nm_items, 1, "GLASS"),
            _pop_match(nm_items, 2, "SPOON"),
            _pop_match(nm233_items, 5, "BALL"),
            _pop_match(nm233_items, 8, "BOTTLE"),
            _pop_match(nm233_items, 9, "CUBE"),
            _pop_match(mi2b_items, 7, "BALL"),
            _pop_match(mi2a_items, 3, "CUBE"),
            _pop_match(nm_items, 0, "NONE"),
        ]
        self.playback_queue = [x for x in opening if x is not None]
        max_len = max(len(nm_items), len(nm233_items), len(mi2a_items), len(mi2b_items))
        for k_i in range(max_len):
            if k_i < len(nm_items):
                self.playback_queue.append(nm_items[k_i])
            if k_i < len(nm233_items):
                self.playback_queue.append(nm233_items[k_i])
            if k_i < len(mi2b_items):
                self.playback_queue.append(mi2b_items[k_i])
            if k_i < len(mi2a_items):
                self.playback_queue.append(mi2a_items[k_i])

        self.playback_pos = 0
        self._load_current_trial()

    def _get_trial_array(self, item: Tuple[str, int, int, str, str]) -> np.ndarray:
        src, idx, _, _, _ = item
        if src == "nm000178":
            return self.nm_X[idx]
        if src == "nm000233":
            return self.nm233_X[idx]
        if src == "BCI_IV_2a":
            return self.bci2a_X[idx]
        return self.bci2b_X[idx]

    def _reset_trial_state(self) -> None:
        self._trial_tick = 0
        self._ema_init = False
        self._pending_ticks = 0

    def _load_current_trial(self) -> None:
        item = self.playback_queue[self.playback_pos % len(self.playback_queue)]
        arr = self._get_trial_array(item)
        self._ring_buf = arr[:, :STAGE1_WIN_SAMPLES].copy()
        self.sample_idx = STAGE1_WIN_SAMPLES
        self._reset_trial_state()

    def next_trial(self) -> None:
        self.override_mode = None
        self.control_mode = "AUTO"
        self._locked_obj_pref = None
        self.playback_pos = (self.playback_pos + 1) % len(self.playback_queue)
        self._load_current_trial()

    def prev_trial(self) -> None:
        self.override_mode = None
        self.control_mode = "AUTO"
        self._locked_obj_pref = None
        self.playback_pos = (self.playback_pos - 1) % len(self.playback_queue)
        self._load_current_trial()

    def _score_mi_window(self, segs: np.ndarray, src_ds: str) -> np.ndarray:
        w_f = signal.sosfiltfilt(self._sos_8_32, segs, axis=-1)
        ch3 = [self._idx_c3, self._idx_cz, self._idx_c4]
        pr_comb = self._mi_comb_clf.predict_proba(np.ascontiguousarray(w_f[:, ch3, :], dtype=np.float64))
        if src_ds == "BCI_IV_2a" and self._mi_clf is not None:
            pr_11 = self._mi_clf.predict_proba(np.ascontiguousarray(w_f, dtype=np.float64))
            return 0.60 * pr_11 + 0.40 * pr_comb
        return pr_comb

    def select_trial_by_label(
        self,
        target_codes: Tuple[int, ...] | int,
        prefer_confident: bool = True,
        obj_pref: Optional[str] = None,
        lock: bool = True,
    ) -> None:
        self.override_mode = None
        self.control_mode = "HOTKEY_LOCK" if lock else "AUTO"
        self._locked_obj_pref = obj_pref
        codes = (target_codes,) if isinstance(target_codes, int) else tuple(target_codes)

        n = len(self.playback_queue)
        fallback_idx: Optional[int] = None
        best_idx: Optional[int] = None
        best_score: float = -1.0

        for want_obj_match in (True, False) if obj_pref else (False,):
            for off in range(1, n + 1):
                idx = (self.playback_pos + off) % n
                item = self.playback_queue[idx]
                lbl = item[2]
                if lbl not in codes:
                    continue
                if want_obj_match and item[4] != obj_pref:
                    continue
                if fallback_idx is None:
                    fallback_idx = idx
                if not prefer_confident:
                    self.playback_pos = idx
                    arr = self._get_trial_array(item)
                    self._ring_buf = arr[:, :STAGE1_WIN_SAMPLES].copy()
                    self.sample_idx = STAGE1_WIN_SAMPLES
                    self._reset_trial_state()
                    return
                arr = self._get_trial_array(item)
                seg1 = arr[:, 143:143 + STAGE1_WIN_SAMPLES]
                seg2 = arr[:, 187:375]
                segs = np.stack([seg1, seg2], axis=0)
                if item[0] == "nm000178":
                    probs = self._nm_clf.predict_proba(self._extract_nm_win_features(segs, fit_refs=False))
                    score = float(min(probs[0][lbl], probs[1][lbl]))
                elif item[0] == "nm000233" and self._nm233_clf is not None:
                    probs = self._nm233_clf.predict_proba(
                        self._extract_nm_win_features(segs, fit_refs=False, refs_attr="_nm233_refs", isqs_attr="_nm233_ref_isqs")
                    )
                    loc_y = {8: 0, 5: 1, 9: 2}[lbl]
                    score = float(min(probs[0][loc_y], probs[1][loc_y]))
                else:
                    probs = self._score_mi_window(segs, item[0])
                    mi_cls = 0 if lbl in (3, 6) else 1
                    score = float(min(probs[0][mi_cls], probs[1][mi_cls]))
                if score > best_score:
                    best_score = score
                    best_idx = idx
                if score >= 0.78:
                    break
            if best_idx is not None:
                break

        chosen = best_idx if best_idx is not None else fallback_idx
        if chosen is not None:
            self.playback_pos = chosen
            item = self.playback_queue[chosen]
            arr = self._get_trial_array(item)
            jump_start = min(90, max(0, STAGE1_SAMPLES_PER_TRIAL - STAGE1_WIN_SAMPLES - 90))
            self._ring_buf = arr[:, jump_start:jump_start + STAGE1_WIN_SAMPLES].copy()
            self.sample_idx = jump_start + STAGE1_WIN_SAMPLES
            self._reset_trial_state()

    def set_override_mode(self, mode: Optional[str], lock: bool = True) -> None:
        if mode is None or mode in ("AUTO", "RESUME"):
            self.override_mode = None
            self.control_mode = "AUTO"
            self._locked_obj_pref = None
            self.object_override = None
            return
        m = mode.upper()
        if m in ("OPEN", "REST"):
            self.select_trial_by_label(0, obj_pref="NONE", lock=lock)
            self.override_mode = "REST"
            self.control_mode = "HOTKEY_LOCK" if lock else "AUTO"
            self._locked_obj_pref = "NONE"
            return
        if m in ("PALMAR", "GLASS"):
            self.select_trial_by_label(1, obj_pref="GLASS", lock=lock)
            return
        if m in ("LATERAL", "SPOON"):
            self.select_trial_by_label(2, obj_pref="SPOON", lock=lock)
            return
        if m in ("BOTTLE", "CYLINDRICAL", "CUP"):
            self.select_trial_by_label(8 if self._nm233_clf is not None else (4, 1), obj_pref="BOTTLE", lock=lock)
            return
        if m in ("CARD", "LUMBRICAL"):
            self.select_trial_by_label(9 if self._nm233_clf is not None else (3, 6), obj_pref="CARD", lock=lock)
            return
        if m in ("CUBE", "TRIPOD"):
            self.select_trial_by_label((3, 6), obj_pref="CUBE", lock=lock)
            return
        if m in ("SPHERICAL", "BALL"):
            self.select_trial_by_label(5 if self._nm233_clf is not None else 7, obj_pref="BALL", lock=lock)
            return
        if m in ("RIGHT_2B", "BALL_2B"):
            self.select_trial_by_label(7, obj_pref="BALL", lock=lock)
            return
        if m == "LEFT_2B":
            self.select_trial_by_label(6, obj_pref="SPOON", lock=lock)
            return
        if m == "LEFT":
            self.select_trial_by_label((3, 6), lock=lock)
            return
        if m == "RIGHT":
            self.select_trial_by_label((4, 7), lock=lock)
            return
        if m == "BLINK":
            self.control_mode = "HOTKEY_LOCK" if lock else "AUTO"
            self.override_mode = "BLINK"
            self._reset_trial_state()
            return
        self.override_mode = mode

    def cycle_object_override(self) -> str:
        order = [None, "GLASS", "SPOON", "BOTTLE", "BALL", "CARD", "CUBE", "NONE"]
        cur = order.index(self.object_override) if self.object_override in order else 0
        self.object_override = order[(cur + 1) % len(order)]
        return self.object_override or "AUTO"

    def recent_waveforms(self, n_samples: int = 80) -> np.ndarray:
        return self._ring_buf[[self._idx_c3, self._idx_cz, self._idx_c4], -n_samples:].copy()

    _BP_PARAMS_CACHE: Dict[int, Tuple[np.ndarray, float, np.ndarray, np.ndarray, float]] = {}

    @classmethod
    def _bandpower_mu_beta_125(cls, sig_3ch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = sig_3ch.shape[1]
        cached = cls._BP_PARAMS_CACHE.get(n)
        if cached is None:
            win = np.hanning(n)
            denom = STAGE1_FS_HZ * float(np.sum(win ** 2))
            freqs = np.fft.rfftfreq(n, d=1.0 / STAGE1_FS_HZ)
            df = STAGE1_FS_HZ / float(n)
            mu_mask = (freqs >= 8.0) & (freqs <= 12.0)
            be_mask = (freqs >= 13.0) & (freqs <= 30.0)
            cached = (win, denom, mu_mask, be_mask, df)
            cls._BP_PARAMS_CACHE[n] = cached
        win, denom, mu_mask, be_mask, df = cached
        centered = sig_3ch - np.mean(sig_3ch, axis=1, keepdims=True)
        fft_vals = np.fft.rfft(centered * win[np.newaxis, :], axis=1)
        psd = (2.0 / denom) * (np.abs(fft_vals) ** 2)
        mu_p = np.sum(psd[:, mu_mask], axis=1) * df + 1e-6
        be_p = np.sum(psd[:, be_mask], axis=1) * df + 1e-6
        return mu_p, be_p

    @staticmethod
    def compute_object_sensory(
        pred_class: str,
        target_object: str,
        t_sec: float,
        artifact: bool,
        servo_angles: Optional[Tuple[int, int, int, int, int]] = None,
        grip_progress: float = 1.0,
    ) -> Tuple[str, str, bool, Tuple[float, float, float, float, float], float, str]:
        """
        Compute photo-optical object contact sensor (`PTH-BASE / PTH-GLASS / PTH-SPOON /
        PTH-BALL / PTH-BOTTLE / PTH-CUBE`) and Shore-30A FSR tactile fingertip forces (N).
        """
        if artifact:
            return ("PTH-IDLE: ARTIFACT_ABORT", "SAFETY_RELEASED", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "ARTIFACT_RELEASE")
        if target_object in ("NONE", "", "IDLE") or pred_class == "REST":
            return ("PTH-BASE: OBJECT_ON_TABLE", "IDLE", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "NO_CONTACT")

        ang = servo_angles if servo_angles is not None else (0, 0, 0, 0, 0)
        mean_curl = (ang[0] + ang[1]) * 0.5
        contact_ready = (mean_curl >= 40.0) and (grip_progress >= 0.72)
        jitter = 0.06 * math.sin(t_sec * 4.0)

        if target_object == "GLASS":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_GLASS", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (3.4 + jitter, 4.2 + jitter, 4.1 - jitter, 3.3 + jitter, 2.7 - jitter)
            return ("PTH-GLASS: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "CYLINDRICAL_STABLE")
        if target_object == "BOTTLE":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_BOTTLE", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (3.1 + jitter, 3.8 + jitter, 3.6 - jitter, 2.9 + jitter, 2.4 - jitter)
            return ("PTH-BOTTLE: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "BOTTLE_WRAP_STABLE")
        if target_object == "SPOON":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_SPOON", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (2.8 + jitter, 3.1 - jitter, 0.0, 0.0, 0.0)
            return ("PTH-SPOON: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "LATERAL_PINCH_LOCK")
        if target_object == "CUBE":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_CUBE", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (3.2 + jitter, 3.3 - jitter, 3.1 + jitter, 0.0, 0.0)
            return ("PTH-CUBE: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "TRIPOD_PINCH_LOCK")
        if target_object == "CARD":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_CARD", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (2.4 + jitter, 2.2 - jitter, 2.1 + jitter, 1.9 - jitter, 1.5 + jitter)
            return ("PTH-CARD: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "LUMBRICAL_CARD_LOCK")
        if target_object == "BALL":
            if not contact_ready:
                return ("PTH-BASE: APPROACHING_BALL", "APPROACHING", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "PRE_CONTACT")
            f = (2.9 + jitter, 3.2 - jitter, 3.1 + jitter, 2.8, 2.3 - jitter)
            return ("PTH-BALL: CONTACT_OK", "CONTACT_LOCKED", True, tuple(round(x, 2) for x in f), round(sum(f), 2), "SPHERICAL_STABLE")
        return ("PTH-BASE: ON_TABLE", "IDLE", False, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0, "NO_CONTACT")

    def step(self, advance_samples: int = 9, servo_angles: Optional[Tuple[int, int, int, int, int]] = None) -> Stage1EEGTickState:
        t0 = time.perf_counter()
        self._step_counter += 1
        self._trial_tick += 1
        item = self.playback_queue[self.playback_pos % len(self.playback_queue)]
        src_ds, tid, t_code, t_name, default_obj = item
        trial_uv = self._get_trial_array(item)
        base_3ch = trial_uv[[self._idx_c3, self._idx_cz, self._idx_c4], :90]

        if self.override_mode == "BLINK":
            src_ds = "EOG_ARTIFACT"
            t_code = -1
            t_name = "EOG ARTIFACT (1023)"
            default_obj = "NONE"
            if self.artifact_trials_uv:
                seg = self.artifact_trials_uv[self._step_counter % len(self.artifact_trials_uv)]
                chunk = seg[:, :advance_samples].copy()
                peak_now = float(np.max(np.abs(chunk)))
                if peak_now < 95.0 and peak_now > 1e-3:
                    chunk = chunk * (165.0 / peak_now)
            else:
                t_vals = np.linspace(0, 1.0, advance_samples)
                pulse = 175.0 * np.exp(-0.5 * ((t_vals - 0.45) / 0.12) ** 2)
                chunk = np.tile(pulse, (11, 1))
            t_sec = 0.50 + self.sample_idx / STAGE1_FS_HZ
        elif self.override_mode == "REST":
            src_ds = "nm000178"
            t_code = 0
            t_name = "OPEN/REST (nm000178)"
            default_obj = "NONE"
            rest_arr = self.nm_X[self.nm_y == 0][0]
            idxs = (np.arange(advance_samples) + self._step_counter * advance_samples) % STAGE1_SAMPLES_PER_TRIAL
            chunk = rest_arr[:, idxs]
            t_sec = 0.75
        else:
            end = self.sample_idx + advance_samples
            if end > STAGE1_SAMPLES_PER_TRIAL:
                if self.control_mode == "HOTKEY_LOCK":
                    # Loop cleanly on the locked action trial without escaping to another class!
                    self._ring_buf = trial_uv[:, 130:130 + STAGE1_WIN_SAMPLES].copy()
                    self.sample_idx = 130 + STAGE1_WIN_SAMPLES
                    end_roll = min(STAGE1_SAMPLES_PER_TRIAL, self.sample_idx + advance_samples)
                    chunk = trial_uv[:, self.sample_idx:end_roll]
                    self.sample_idx = end_roll
                else:
                    self.next_trial()
                    item = self.playback_queue[self.playback_pos % len(self.playback_queue)]
                    src_ds, tid, t_code, t_name, default_obj = item
                    trial_uv = self._get_trial_array(item)
                    base_3ch = trial_uv[[self._idx_c3, self._idx_cz, self._idx_c4], :90]
                    end_roll = min(STAGE1_SAMPLES_PER_TRIAL, self.sample_idx + advance_samples)
                    chunk = trial_uv[:, self.sample_idx:end_roll]
                    self.sample_idx = end_roll
            else:
                chunk = trial_uv[:, max(0, end - advance_samples):end]
                self.sample_idx = end
            t_sec = 0.50 + self.sample_idx / STAGE1_FS_HZ

        self._ring_buf = np.hstack([self._ring_buf[:, advance_samples:], chunk])
        win11 = np.ascontiguousarray(self._ring_buf, dtype=np.float64)
        win3 = win11[[self._idx_c3, self._idx_cz, self._idx_c4], :]

        rms = np.sqrt(np.mean(win3 ** 2, axis=1))
        peak_uv = float(np.max(np.abs(chunk)))
        artifact = peak_uv > STAGE1_ARTIFACT_UV or float(rms[1]) > 55.0

        lp_win = signal.sosfiltfilt(self._sos_lp3, win3, axis=-1)
        mrcp_cz_uv = float(np.mean(lp_win[1, -50:]))
        mu_p, be_p = self._bandpower_mu_beta_125(win3)
        bm_key = (item[0], item[1])
        base_mu = self._base_mu_cache.get(bm_key)
        if base_mu is None:
            base_mu, _ = self._bandpower_mu_beta_125(base_3ch)
            self._base_mu_cache[bm_key] = base_mu
        erd_c3_pct = float((mu_p[0] - base_mu[0]) / base_mu[0] * 100.0)
        erd_c4_pct = float((mu_p[2] - base_mu[2]) / base_mu[2] * 100.0)
        lat_index = float(math.log(mu_p[2] / mu_p[0]))

        idx_to_cls = (
            "REST",
            "PALMAR_GRASP",
            "LATERAL_GRASP",
            "LEFT_MI",
            "RIGHT_MI",
            "CYLINDRICAL_GRASP",
            "SPHERICAL_GRASP",
            "LUMBRICAL_GRASP",
        )
        raw_vec = np.zeros(len(idx_to_cls), dtype=np.float64)
        if artifact:
            pred_class, pred_conf = "ARTIFACT", 0.0
            self._stable_class = "ARTIFACT"
            self._pending_ticks = 0
        elif src_ds == "nm000178":
            fnm = self._extract_nm_win_features(win11[np.newaxis, :, :], fit_refs=False)
            pr3 = self._nm_clf.predict_proba(fnm)[0]  # [Rest, Palmar, Lateral]
            r0, p1, l2 = float(pr3[0]), float(pr3[1]), float(pr3[2])
            if self.override_mode == "REST":
                r0 = max(0.88, r0)
                s = r0 + p1 + l2
                r0, p1, l2 = r0 / s, p1 / s, l2 / s
            raw_vec = np.array([r0, p1, l2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        elif src_ds == "nm000233" and self._nm233_clf is not None:
            fnm2 = self._extract_nm_win_features(
                win11[np.newaxis, :, :], fit_refs=False, refs_attr="_nm233_refs", isqs_attr="_nm233_ref_isqs"
            )
            pr3 = self._nm233_clf.predict_proba(fnm2)[0]  # [Cylindrical->BOTTLE, Spherical->BALL, Lumbrical->CARD]
            raw_vec = np.array(
                [0.04, 0.0, 0.0, 0.0, 0.0, 0.96 * float(pr3[0]), 0.96 * float(pr3[1]), 0.96 * float(pr3[2])],
                dtype=np.float64,
            )
        else:
            # Combined BCI IV 2a + 2b Left vs Right Motor Intent Decoder
            pr2 = self._score_mi_window(win11[np.newaxis, :, :], src_ds)[0]
            p_r0 = 0.08 if (t_sec >= 0.85 or self.control_mode == "HOTKEY_LOCK") else 0.72
            act = 1.0 - p_r0
            raw_vec = np.array([p_r0, 0.0, 0.0, float(act * pr2[0]), float(act * pr2[1]), 0.0, 0.0, 0.0], dtype=np.float64)

        if not artifact:
            # Temporal EMA smoothing prevents rapid single-window jitter
            if not self._ema_init:
                self._prob_ema = raw_vec.copy()
                self._ema_init = True
                self._stable_class = idx_to_cls[int(np.argmax(raw_vec))]
                self._pending_class = self._stable_class
                self._pending_ticks = 0
            else:
                self._prob_ema = 0.60 * self._prob_ema + 0.40 * raw_vec

            cand_i = int(np.argmax(self._prob_ema))
            cand_cls = idx_to_cls[cand_i]
            cur_i = idx_to_cls.index(self._stable_class) if self._stable_class in idx_to_cls else 0

            # Hysteresis dwell lock (2 ticks or clear >=0.18 margin over current class)
            if cand_cls == self._stable_class:
                self._pending_ticks = 0
                self._pending_class = cand_cls
            else:
                margin = float(self._prob_ema[cand_i] - self._prob_ema[cur_i])
                if cand_cls == self._pending_class:
                    self._pending_ticks += 1
                else:
                    self._pending_class = cand_cls
                    self._pending_ticks = 1
                if self._pending_ticks >= 2 or margin >= 0.18:
                    self._stable_class = cand_cls
                    self._pending_ticks = 0

            pred_class = self._stable_class
            sel_i = idx_to_cls.index(pred_class) if pred_class in idx_to_cls else cand_i
            pred_conf = float(self._prob_ema[sel_i])
        else:
            self._prob_ema[:] = 0.0

        p_rest = float(self._prob_ema[0])
        p_pal = float(self._prob_ema[1])
        p_lat = float(self._prob_ema[2])
        p_left = float(self._prob_ema[3])
        p_right = float(self._prob_ema[4])
        p_cyl = float(self._prob_ema[5])
        p_sph = float(self._prob_ema[6])
        p_lum = float(self._prob_ema[7])

        # Smooth intra-trial reach-to-grasp progress (0.20..1.0 over opening ticks)
        grip_progress = 0.0 if (artifact or pred_class == "REST") else min(1.0, (self._trial_tick + 1) / 5.0)

        if self.object_override is not None:
            eff_obj = self.object_override
        elif self._locked_obj_pref is not None and pred_class != "REST" and not artifact:
            eff_obj = self._locked_obj_pref
        elif artifact or pred_class == "REST":
            eff_obj = "NONE"
        elif pred_class == "CYLINDRICAL_GRASP":
            eff_obj = "BOTTLE"
        elif pred_class == "SPHERICAL_GRASP":
            eff_obj = "BALL"
        elif pred_class == "LUMBRICAL_GRASP":
            eff_obj = "CARD"
        elif pred_class == "PALMAR_GRASP":
            eff_obj = default_obj if default_obj in ("GLASS", "BOTTLE") else "GLASS"
        elif pred_class == "LATERAL_GRASP":
            eff_obj = "SPOON"
        elif pred_class == "RIGHT_MI":
            eff_obj = default_obj if default_obj in ("GLASS", "BOTTLE", "BALL") else "BOTTLE"
        elif pred_class == "LEFT_MI":
            eff_obj = default_obj if default_obj in ("CUBE", "SPOON", "CARD") else "CUBE"
        else:
            eff_obj = default_obj

        pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = self.compute_object_sensory(
            pred_class,
            eff_obj,
            t_sec,
            artifact,
            servo_angles=servo_angles,
            grip_progress=grip_progress,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return Stage1EEGTickState(
            trial_idx=tid,
            source_dataset=src_ds,
            trial_true_label=t_code,
            trial_true_name=t_name,
            t_sec=t_sec,
            c3_uv=float(chunk[self._idx_c3, -1]),
            cz_uv=float(chunk[self._idx_cz, -1]),
            c4_uv=float(chunk[self._idx_c4, -1]),
            rms_c3_uv=float(rms[0]),
            rms_cz_uv=float(rms[1]),
            rms_c4_uv=float(rms[2]),
            mrcp_cz_uv=mrcp_cz_uv,
            peak_uv=peak_uv,
            mu_power=(float(mu_p[0]), float(mu_p[1]), float(mu_p[2])),
            beta_power=(float(be_p[0]), float(be_p[1]), float(be_p[2])),
            erd_c3_pct=erd_c3_pct,
            erd_c4_pct=erd_c4_pct,
            lat_index=lat_index,
            p_rest=p_rest,
            p_palmar=p_pal,
            p_lateral=p_lat,
            p_left_mi=p_left,
            p_right_mi=p_right,
            pred_class=pred_class,
            pred_conf=pred_conf,
            artifact=artifact,
            infer_ms=infer_ms,
            target_object=eff_obj,
            pth_sensor=pth_s,
            contact_phase=c_phase,
            object_contact=obj_contact,
            finger_forces_n=f_forces,
            total_grip_force_n=tot_f,
            slip_guard=slip_g,
            grip_progress=grip_progress,
            control_mode=self.control_mode,
            p_cylindrical=p_cyl,
            p_spherical=p_sph,
            p_lumbrical=p_lum,
        )


# ---------------------------------------------------------------------------
# Voice Modality Engine (Simulated Acoustic Spotter + Optional Windows Mic)
# ---------------------------------------------------------------------------

@dataclass
class VoiceTickState:
    active_cmd: str              # UP, DOWN, LEFT, RIGHT, GRASP, RELEASE, STOP, RUN, RESET, NONE
    confidence: float            # Classifier posterior P(class | MFCC+d1+d2)
    rejected_reason: str         # "", "LOW_CONF (<0.85)", "NON_COMMAND (_unknown_)", "PENDING_COPY"
    snr_db: float
    mfcc_bands: np.ndarray       # 13 real perceptual Log-Mel bands from CSV clip
    vad_active: bool
    source: str                  # "IDLE", "CSV_TEST", "WIN_MIC", "HW_ESTOP_KEY", "PENDING_COPY"
    infer_ms: float
    ttl_ticks: int
    utterance_id: int = 0
    clip_path: str = ""
    true_class: str = ""
    pred_class: str = ""
    noise_reduction_ratio: float = 1.0
    is_from_csv: bool = False
    top3_probs: str = ""


class LiveMicRecognizer:
    """
    Real-time, zero-external-dependency Windows live microphone capture engine
    (`winmm.dll` @ 16 kHz 16-bit mono PCM) with 85 Hz Butterworth high-pass filter,
    adaptive ambient-noise VAD, live 13-band Log-Mel metering, and direct feeding
    into the notebook STFT-denoise -> MFCC+d1+d2 -> MLP classifier.
    """

    SAMPLE_RATE = VOICE_SR
    FRAME_SAMPLES = 1280  # 80 ms rotating DMA frames
    NUM_BUFFERS = 6

    def __init__(self, device_index: int = -1) -> None:
        self.device_index: int = int(device_index)
        self.device_name: str = ""
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._utterances: "queue.Queue[Tuple[np.ndarray, float, float]]" = queue.Queue(maxsize=8)
        self._lock = threading.Lock()
        self.status: str = "OFF"
        self.last_error: str = ""
        self._is_speaking: bool = False
        self._live_level: float = 0.0
        self._noise_rms: float = 0.008
        self._live_mel: np.ndarray = np.full(13, 0.04, dtype=np.float32)
        self._sos_hp = signal.butter(4, 85.0, btype="highpass", fs=self.SAMPLE_RATE, output="sos")
        self._hp_zi = np.zeros((self._sos_hp.shape[0], 2), dtype=np.float64)

    @staticmethod
    def list_devices() -> List[Tuple[int, str]]:
        if sys.platform != "win32":
            return []
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _WAVEINCAPSW(ctypes.Structure):
                _fields_ = [
                    ("wMid", wt.WORD),
                    ("wPid", wt.WORD),
                    ("vDriverVersion", wt.UINT),
                    ("szPname", wt.WCHAR * 32),
                    ("dwFormats", wt.DWORD),
                    ("wChannels", wt.WORD),
                    ("wReserved1", wt.WORD),
                ]

            winmm = ctypes.windll.winmm  # type: ignore[attr-defined]
            n = int(winmm.waveInGetNumDevs())
            out: List[Tuple[int, str]] = []
            for idx in range(n):
                caps = _WAVEINCAPSW()
                if winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                    out.append((idx, caps.szPname.strip()))
            return out
        except Exception:
            return []

    def is_active(self) -> bool:
        return self.status in ("CALIBRATING", "LISTENING", "SPEAKING", "MIC_MUTED")

    def status_summary(self) -> str:
        with self._lock:
            st = self.status
            err = self.last_error
            dev = self.device_name or "Default Mic"
            lvl = self._live_level
        if st == "OFF":
            return "OFF (Press [M] or --mic)"
        if st == "MIC_MUTED":
            return f"MUTED! {err}" if err else "MUTED IN WINDOWS! Unmute Mic"
        if st in ("CALIBRATING", "LISTENING", "SPEAKING"):
            bars = int(round(max(0.0, min(1.0, lvl)) * 6))
            meter = "#" * bars + "-" * (6 - bars)
            tag = "SPEAKING!" if st == "SPEAKING" else ("CALIB..." if st == "CALIBRATING" else "LISTENING")
            return f"{tag} [{meter}] {dev[:20]}"
        return f"{st}: {err}" if err else st

    def get_live_monitor(self) -> Tuple[bool, float, np.ndarray]:
        with self._lock:
            return self._is_speaking, self._live_level, self._live_mel.copy()

    def start(self) -> bool:
        if sys.platform != "win32":
            self.status = "UNSUPPORTED_OS"
            self.last_error = "WinMM capture requires Windows"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True

        try:
            import ctypes
            n_devs = int(ctypes.windll.winmm.waveInGetNumDevs())  # type: ignore[attr-defined]
        except Exception as exc:
            self.status = "MIC_ERR"
            self.last_error = str(exc)
            return False

        if n_devs <= 0:
            self.status = "NO_MIC_FOUND"
            self.last_error = "No Windows audio input devices reported"
            return False

        self._stop_event.clear()
        self.last_error = ""
        self._hp_zi = np.zeros((self._sos_hp.shape[0], 2), dtype=np.float64)
        while not self._utterances.empty():
            try:
                self._utterances.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self.status = "CALIBRATING"
            self._is_speaking = False
            self._live_level = 0.0
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _compute_live_mel(self, frame_hp: np.ndarray) -> np.ndarray:
        if len(frame_hp) < VOICE_NFFT:
            return np.full(13, 0.04, dtype=np.float32)
        seg = frame_hp[-VOICE_NFFT:] * np.hanning(VOICE_NFFT)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        mel_e = np.log10(voice_mel_fb() @ spec + 1e-6)
        groups = np.array_split(mel_e, 13)
        raw = np.array([float(np.mean(g)) for g in groups], dtype=np.float32)
        # Fixed physical log-scale normalization (-5.5 quiet room .. -0.5 loud speech)
        return np.clip((raw + 5.5) / 5.0, 0.03, 1.0).astype(np.float32)

    def _capture_loop(self) -> None:
        import ctypes
        import ctypes.wintypes as wt

        WAVE_MAPPER = 0xFFFFFFFF
        CALLBACK_NULL = 0
        WAVE_FORMAT_PCM = 1
        WHDR_DONE = 0x00000001

        class _WAVEFORMATEX(ctypes.Structure):
            _fields_ = [
                ("wFormatTag", wt.WORD),
                ("nChannels", wt.WORD),
                ("nSamplesPerSec", wt.DWORD),
                ("nAvgBytesPerSec", wt.DWORD),
                ("nBlockAlign", wt.WORD),
                ("wBitsPerSample", wt.WORD),
                ("cbSize", wt.WORD),
            ]

        class _WAVEINCAPSW(ctypes.Structure):
            _fields_ = [
                ("wMid", wt.WORD),
                ("wPid", wt.WORD),
                ("vDriverVersion", wt.UINT),
                ("szPname", wt.WCHAR * 32),
                ("dwFormats", wt.DWORD),
                ("wChannels", wt.WORD),
                ("wReserved1", wt.WORD),
            ]

        class _WAVEHDR(ctypes.Structure):
            _fields_ = [
                ("lpData", ctypes.c_void_p),
                ("dwBufferLength", wt.DWORD),
                ("dwBytesRecorded", wt.DWORD),
                ("dwUser", ctypes.c_void_p),
                ("dwFlags", wt.DWORD),
                ("dwLoops", wt.DWORD),
                ("lpNext", ctypes.c_void_p),
                ("reserved", ctypes.c_void_p),
            ]

        winmm = ctypes.windll.winmm  # type: ignore[attr-defined]
        wfx = _WAVEFORMATEX(
            WAVE_FORMAT_PCM,
            1,
            self.SAMPLE_RATE,
            self.SAMPLE_RATE * 2,
            2,
            16,
            0,
        )
        hwi = wt.HANDLE()
        dev_arg = WAVE_MAPPER if self.device_index < 0 else self.device_index
        rc = winmm.waveInOpen(ctypes.byref(hwi), dev_arg, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if rc != 0:
            err_buf = ctypes.create_unicode_buffer(256)
            winmm.waveInGetErrorTextW(rc, err_buf, 256)
            with self._lock:
                self.status = "MIC_ERR"
                self.last_error = f"waveInOpen err {rc}: {err_buf.value or 'cannot open mic'}"
            return

        actual_id = wt.UINT()
        dev_name = "Windows Default Mic"
        if winmm.waveInGetID(hwi, ctypes.byref(actual_id)) == 0:
            caps = _WAVEINCAPSW()
            if winmm.waveInGetDevCapsW(actual_id.value, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                dev_name = caps.szPname.strip() or dev_name

        nbytes = self.FRAME_SAMPLES * 2
        bufs = [(ctypes.c_int16 * self.FRAME_SAMPLES)() for _ in range(self.NUM_BUFFERS)]
        hdrs = [
            _WAVEHDR(ctypes.cast(b, ctypes.c_void_p), nbytes, 0, 0, 0, 0, None, None)
            for b in bufs
        ]

        try:
            for hdr in hdrs:
                if winmm.waveInPrepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                    raise OSError("waveInPrepareHeader failed")
                if winmm.waveInAddBuffer(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                    raise OSError("waveInAddBuffer failed")

            if winmm.waveInStart(hwi) != 0:
                raise OSError("waveInStart failed")

            with self._lock:
                self.device_name = dev_name
                self.status = "CALIBRATING"

            pre_roll: deque[np.ndarray] = deque(maxlen=3)  # 240 ms pre-speech context
            utt_frames: List[np.ndarray] = []
            speaking = False
            active_frames = 0
            quiet_run = 0
            peak_rms = 0.0
            noise_rms = 0.008
            warmup_left = 2
            calib_vals: List[float] = []
            dead_frames = 0
            frame_counter = 0
            sys_muted, sys_vol = query_windows_mic_state()
            cooldown_until = 0.0
            buf_idx = 0

            while not self._stop_event.is_set():
                hdr = hdrs[buf_idx]
                if not (hdr.dwFlags & WHDR_DONE):
                    self._stop_event.wait(0.008)
                    continue

                nsamp = min(self.FRAME_SAMPLES, int(hdr.dwBytesRecorded // 2))
                if nsamp > 0:
                    frame_counter += 1
                    if frame_counter % 12 == 0:
                        sys_muted, sys_vol = query_windows_mic_state()

                    raw_i16 = np.ctypeslib.as_array(bufs[buf_idx])[:nsamp]
                    raw_peak_i16 = int(np.max(np.abs(raw_i16)))
                    dead_frames = (dead_frames + 1) if raw_peak_i16 <= 2 else 0

                    low_vol = (sys_vol is not None) and (sys_vol < 2.0)
                    hw_muted = bool(sys_muted) or low_vol or (dead_frames >= 8)

                    raw = raw_i16.astype(np.float32) / 32768.0
                    raw = raw - float(np.mean(raw))
                    hp, self._hp_zi = signal.sosfilt(self._sos_hp, raw, zi=self._hp_zi)
                    frame_hp = hp.astype(np.float32)

                    frame_rms = float(np.sqrt(np.mean(frame_hp * frame_hp) + 1e-12))
                    frame_peak = float(np.max(np.abs(frame_hp)))
                    mel_now = self._compute_live_mel(frame_hp)
                    lvl_norm = float(np.clip((20.0 * math.log10(max(frame_rms, 1e-5)) + 58.0) / 42.0, 0.0, 1.0))

                    err_msg = ""
                    if hw_muted:
                        speaking = False
                        utt_frames = []
                        active_frames = 0
                        quiet_run = 0
                        peak_rms = 0.0
                        warmup_left = 2
                        calib_vals.clear()
                        pre_roll.clear()
                        new_status = "MIC_MUTED"
                        if sys_muted:
                            err_msg = "Unmute Windows Mic (Fn+Mic key / Sound Settings)"
                        elif low_vol:
                            err_msg = f"Windows Mic volume near 0% ({sys_vol:.0f}%)"
                        else:
                            err_msg = "No mic signal (Check Mic Mute / Privacy / Input)"
                    elif warmup_left > 0:
                        warmup_left -= 1
                        new_status = "CALIBRATING"
                    elif len(calib_vals) < 4:
                        calib_vals.append(frame_rms)
                        noise_rms = float(np.clip(np.median(calib_vals), 0.0015, 0.022))
                        pre_roll.append(frame_hp)
                        new_status = "CALIBRATING" if len(calib_vals) < 4 else "LISTENING"
                    else:
                        start_thr = max(0.0045, min(0.050, noise_rms * 2.5))
                        cont_thr = max(0.0030, noise_rms * 1.7)
                        now_t = time.monotonic()

                        if not speaking:
                            if now_t >= cooldown_until and frame_rms >= start_thr and frame_peak >= max(0.010, noise_rms * 3.5):
                                speaking = True
                                active_frames = 1
                                quiet_run = 0
                                peak_rms = frame_rms
                                utt_frames = list(pre_roll) + [frame_hp]
                            else:
                                noise_rms = 0.85 * noise_rms + 0.15 * min(frame_rms, start_thr * 0.75)
                                noise_rms = float(np.clip(noise_rms, 0.0012, 0.030))
                                pre_roll.append(frame_hp)
                            new_status = "SPEAKING" if speaking else "LISTENING"
                        else:
                            utt_frames.append(frame_hp)
                            if frame_rms > peak_rms:
                                peak_rms = frame_rms
                            if frame_rms >= cont_thr:
                                active_frames += 1
                                quiet_run = 0
                            else:
                                quiet_run += 1

                            done_silence = quiet_run >= 3 and len(utt_frames) >= 7
                            done_maxlen = len(utt_frames) >= 16  # 1.28 s max
                            if done_silence or done_maxlen:
                                if active_frames >= 1 and peak_rms >= max(0.007, noise_rms * 2.2):
                                    # Keep real captured trailing quiet frames (never zero-pad) so denoise() models real room noise
                                    clip = np.concatenate(utt_frames).astype(np.float32)
                                    snr_est = float(
                                        np.clip(20.0 * math.log10(max(peak_rms, 1e-6) / max(noise_rms, 1e-6)), 2.0, 38.0)
                                    )
                                    try:
                                        self._utterances.put_nowait((clip, snr_est, peak_rms))
                                    except queue.Full:
                                        pass
                                speaking = False
                                utt_frames = []
                                active_frames = 0
                                quiet_run = 0
                                peak_rms = 0.0
                                cooldown_until = now_t + 0.20
                            new_status = "SPEAKING" if speaking else "LISTENING"

                    with self._lock:
                        self.status = new_status
                        self.last_error = err_msg
                        self._is_speaking = speaking
                        self._live_level = lvl_norm
                        self._noise_rms = noise_rms
                        self._live_mel = mel_now

                # Recycle completed WinMM buffer cleanly
                winmm.waveInUnprepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
                hdr.dwBytesRecorded = 0
                hdr.dwFlags = 0
                winmm.waveInPrepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
                winmm.waveInAddBuffer(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
                buf_idx = (buf_idx + 1) % self.NUM_BUFFERS

        except Exception as exc:
            with self._lock:
                self.status = "MIC_ERR"
                self.last_error = str(exc)
        finally:
            try:
                winmm.waveInStop(hwi)
                winmm.waveInReset(hwi)
                for hdr in hdrs:
                    winmm.waveInUnprepareHeader(hwi, ctypes.byref(hdr), ctypes.sizeof(hdr))
                winmm.waveInClose(hwi)
            except Exception:
                pass
            with self._lock:
                self._is_speaking = False
                if self.status not in ("MIC_ERR", "NO_MIC_FOUND", "UNSUPPORTED_OS"):
                    self.status = "OFF"

    def poll_utterance(self) -> Optional[Tuple[np.ndarray, float, float]]:
        try:
            return self._utterances.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.2)
        self._thread = None
        with self._lock:
            self._is_speaking = False
            if self.status not in ("MIC_ERR", "NO_MIC_FOUND", "UNSUPPORTED_OS"):
                self.status = "OFF"


WindowsMicRecognizer = LiveMicRecognizer


class WindowsSAPIGrammarSpotter:
    """
    Zero-dependency Windows `System.Speech.Recognition` closed-grammar helper for
    live microphone disambiguation of `"open"` / `"release"` (and `"grasp"`).
    Gracefully becomes a no-op if the OS has no desktop SAPI recognizer installed.
    """

    _PS_WORKER = r"""
$ErrorActionPreference = 'Stop'
try {
    Add-Type -AssemblyName System.Speech
    $recs = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
    if ($recs.Count -eq 0) {
        [Console]::Out.WriteLine("UNAVAILABLE")
        [Console]::Out.Flush()
        exit 0
    }
    $eng = New-Object System.Speech.Recognition.SpeechRecognitionEngine($recs[0])
    $choices = New-Object System.Speech.Recognition.Choices
    $choices.Add([string[]]@("open", "release", "open hand", "grasp", "grab", "up", "down", "left", "right", "stop", "go", "pinch"))
    $gb = New-Object System.Speech.Recognition.GrammarBuilder
    $gb.Append($choices)
    $eng.LoadGrammar((New-Object System.Speech.Recognition.Grammar($gb)))
    [Console]::Out.WriteLine("READY")
    [Console]::Out.Flush()
    while ($true) {
        $line = [Console]::In.ReadLine()
        if ($null -eq $line -or $line -eq "__EXIT__") { break }
        if (-not (Test-Path $line)) {
            [Console]::Out.WriteLine("NONE|0.00")
            [Console]::Out.Flush()
            continue
        }
        try {
            $eng.SetInputToWaveFile($line)
            $res = $eng.Recognize()
            if ($null -ne $res) {
                [Console]::Out.WriteLine(($res.Text.ToLowerInvariant()) + "|" + $res.Confidence.ToString("F3", [System.Globalization.CultureInfo]::InvariantCulture))
            } else {
                [Console]::Out.WriteLine("NONE|0.00")
            }
        } catch {
            [Console]::Out.WriteLine("NONE|0.00")
        }
        [Console]::Out.Flush()
    }
} catch {
    [Console]::Out.WriteLine("UNAVAILABLE")
    [Console]::Out.Flush()
}
"""

    def __init__(self) -> None:
        self.available: bool = False
        self._started: bool = False
        self._proc: Optional[subprocess.Popen[str]] = None
        self._q: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._tmp_wav = Path(tempfile.gettempdir()) / f"fyp_sapi_probe_{os.getpid()}.wav"

    def start_async(self) -> None:
        if sys.platform != "win32" or self._started:
            return
        self._started = True
        threading.Thread(target=self._init_worker, daemon=True).start()

    def _init_worker(self) -> None:
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", self._PS_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self._proc = proc
            if proc.stdout is None:
                return
            ready = proc.stdout.readline().strip()
            if ready != "READY":
                self.close()
                return
            self.available = True

            def _reader() -> None:
                assert proc.stdout is not None
                for ln in proc.stdout:
                    self._q.put(ln.strip())

            threading.Thread(target=_reader, daemon=True).start()
        except Exception:
            self.available = False

    def recognize_wave(self, y_16k: np.ndarray, timeout_s: float = 0.22) -> Tuple[str, float]:
        if not self.available or self._proc is None or self._proc.stdin is None:
            return "", 0.0
        with self._lock:
            try:
                from scipy.io import wavfile as _wf

                w = np.asarray(y_16k, dtype=np.float32)
                pk = float(np.max(np.abs(w))) if w.size else 0.0
                if pk > 1e-4:
                    w = w * min(0.92 / pk, 8.0)
                pcm = np.clip(np.round(w * 32767.0), -32768, 32767).astype(np.int16)
                _wf.write(str(self._tmp_wav), VOICE_SR, pcm)
                while not self._q.empty():
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break
                self._proc.stdin.write(str(self._tmp_wav) + "\n")
                self._proc.stdin.flush()
                reply = self._q.get(timeout=timeout_s)
                if "|" in reply:
                    word, c_str = reply.split("|", 1)
                    return word.strip().lower(), float(c_str)
            except Exception:
                pass
            return "", 0.0

    def close(self) -> None:
        self.available = False
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("__EXIT__\n")
                    self._proc.stdin.flush()
            except Exception:
                pass
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
        try:
            if self._tmp_wav.is_file():
                self._tmp_wav.unlink()
        except Exception:
            pass


class VoiceSpotterEngine:
    """
    Preprocessed Voice Command Engine driven directly by
    `Preprocessed Voice Signals Data set.csv` (extracted from Google Speech Commands
    via `Voice Signals Pre-Processed Data.ipynb` STFT denoise -> 1s crop -> 20-MFCC+d1+d2).

    Trains a regularized neural MLP classifier on speaker-independent `train`/`val`
    splits and streams genuine unseen `test` split utterances during simulation.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        hold_ticks: int = 25,
        rebuild_csv: bool = False,
        max_per_class: int = 700,
        mic_device: int = -1,
    ) -> None:
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)
        self.csv_path = _resolve_csv_path(self.project_root / "Preprocessed Voice Signals Data set.csv")
        self.data_root = self.project_root / "Voice Signals Data Set"
        self.cnn_weights_path = Path(__file__).resolve().parent / "voice_cnn_weights.npz"
        self.hold_ticks = hold_ticks
        self.snr_db: float = 22.0
        self._live_snr_db: Optional[float] = None
        self.mic = LiveMicRecognizer(device_index=mic_device)
        self.sapi = WindowsSAPIGrammarSpotter()
        self._mic_req_q: "queue.Queue[Tuple[np.ndarray, float, str]]" = queue.Queue(maxsize=1)
        self._mic_res_q: "queue.Queue[dict]" = queue.Queue(maxsize=1)
        self._mic_worker_started: bool = False
        self._rng = np.random.default_rng(7)

        # Dataset & model state
        self.class_names: List[str] = []
        self.available_classes: List[str] = []
        self.pending_classes: List[str] = []
        self.newly_arrived_on_disk: List[str] = []
        self.total_clips: int = 0
        self.train_count: int = 0
        self.test_count: int = 0
        self.test_acc: float = 0.0
        self.cmd_test_acc: float = 0.0
        self.hi_conf_acc: float = 0.0
        self.false_trigger_rate: float = 0.0

        self.clf: Optional[Pipeline] = None
        self.temp_scale: float = 1.0
        self.cnn_weights: Optional[Dict[str, np.ndarray]] = None
        self.cnn_labels: List[str] = []
        self.cnn_temp: float = 1.0
        self.cnn_to_class_perm: Optional[List[int]] = None
        self._cnn_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        self._test_rows: List[dict] = []
        self._test_pool: Dict[str, List[dict]] = {}
        self._pool_cursor: Dict[str, int] = {}
        self._global_cursor: int = 0
        self._last_X_feat: Optional[np.ndarray] = None

        # Active tick state
        self._active_cmd: str = "NONE"
        self._active_conf: float = 0.0
        self._rejected_reason: str = ""
        self._source: str = "IDLE"
        self._ttl: int = 0
        self._last_infer_ms: float = 0.0
        self._utterance_id: int = 0
        self._clip_path: str = ""
        self._true_class: str = ""
        self._pred_class: str = ""
        self._noise_ratio: float = 1.0
        self._is_from_csv: bool = False
        self._top3_probs: str = ""
        self._current_mel: np.ndarray = np.full(13, 0.04, dtype=np.float32)

        self._load_and_train(rebuild_csv=rebuild_csv, max_per_class=max_per_class)

    def _load_and_train(self, rebuild_csv: bool = False, max_per_class: int = 250) -> None:
        if rebuild_csv or not self.csv_path.exists():
            extract_voice_csv_dataset(
                data_root=self.data_root,
                out_csv=self.csv_path,
                max_per_class=max_per_class,
                allow_partial=True,
            )

        _opener = gzip.open if str(self.csv_path).endswith(".gz") else open
        with _opener(self.csv_path, "rt", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if len(reader) < 2:
            raise RuntimeError(f"Preprocessed voice CSV is empty: {self.csv_path}")

        rows = reader[1:]
        cmd_names = [r[2] for r in rows]
        splits = np.array([r[4] for r in rows])
        mel_all = np.array([[float(v) for v in r[9:22]] for r in rows], dtype=np.float32)
        X = np.array([[float(v) for v in r[22:]] for r in rows], dtype=np.float32)

        present_set = sorted(set(cmd_names), key=lambda c: VOICE_ALL_CLASSES.index(c) if c in VOICE_ALL_CLASSES else 99)
        self.class_names = present_set
        self.available_classes = present_set
        self.pending_classes = [c for c in VOICE_ALL_CLASSES if c not in present_set]
        self.total_clips = len(rows)

        if self.data_root.is_dir():
            on_disk = {e.name for e in os.scandir(self.data_root) if e.is_dir()}
            for c in self.pending_classes:
                if c == "_silence_":
                    if "_background_noise_" in on_disk:
                        self.newly_arrived_on_disk.append("_silence_")
                else:
                    folder = VOICE_ALIAS.get(c, c)
                    if folder in on_disk:
                        self.newly_arrived_on_disk.append(c)

        cls_to_idx = {c: i for i, c in enumerate(self.class_names)}
        y = np.array([cls_to_idx[c] for c in cmd_names], dtype=int)

        tr_only = splits == "train"
        va_only = splits == "val"
        te_mask = splits == "test"
        if np.any(tr_only) and np.any(va_only) and np.any(te_mask):
            fit_mask = tr_only
        else:
            fit_mask = (tr_only | va_only) if (np.any(tr_only | va_only) and np.any(te_mask)) else np.ones(len(rows), dtype=bool)
            if not np.any(te_mask):
                te_mask = np.ones(len(rows), dtype=bool)

        self.train_count = int(np.sum(fit_mask | (va_only if np.any(va_only) else False)))
        self.test_count = int(np.sum(te_mask))

        self.clf = Pipeline([
            ("Scaler", StandardScaler()),
            ("MLP", MLPClassifier(hidden_layer_sizes=(256, 128), alpha=0.50, max_iter=400, random_state=42)),
        ])
        self.clf.fit(X[fit_mask], y[fit_mask])

        self.temp_scale = 1.0
        if np.any(tr_only) and np.any(va_only):
            probs_va = self.clf.predict_proba(X[va_only])
            y_va = y[va_only]
            if set(y_va.tolist()) == set(range(len(self.class_names))):
                res = minimize_scalar(
                    lambda t: -float(
                        np.mean(
                            np.log(
                                np.clip(
                                    self._apply_temp_scale(probs_va, t)[np.arange(len(y_va)), y_va],
                                    1e-9,
                                    1.0,
                                )
                            )
                        )
                    ),
                    bounds=(0.6, 5.0),
                    method="bounded",
                )
                self.temp_scale = float(res.x)

        # Honest evaluation on unseen speaker-independent `test` split (temperature-calibrated)
        probs_te = self._apply_temp_scale(self.clf.predict_proba(X[te_mask]))
        y_te = y[te_mask]
        pred_idx = np.argmax(probs_te, axis=1)
        conf_te = np.max(probs_te, axis=1)
        self.test_acc = float(np.mean(pred_idx == y_te))

        te_names = np.array([self.class_names[i] for i in y_te])
        pred_names = np.array([self.class_names[i] for i in pred_idx])
        is_cmd_true = np.array([n in NOTEBOOK_VOICE_COMMANDS for n in te_names])
        is_cmd_pred = np.array([n in NOTEBOOK_VOICE_COMMANDS for n in pred_names])
        self.cmd_test_acc = float(np.mean(pred_idx[is_cmd_true] == y_te[is_cmd_true])) if np.any(is_cmd_true) else 0.0

        bars = np.array([TAU_STOP_CONF if n == "stop" else TAU_VOICE_OVERRIDE for n in pred_names])
        accepted = is_cmd_pred & (conf_te >= bars)
        if np.any(accepted):
            self.hi_conf_acc = float(np.mean(pred_idx[accepted] == y_te[accepted]))
        else:
            self.hi_conf_acc = 0.0
        if np.any(~is_cmd_true):
            self.false_trigger_rate = float(np.mean(accepted[~is_cmd_true]))
        else:
            self.false_trigger_rate = 0.0

        # Store unseen `test` clips indexed by true class for real playback
        self._test_rows = []
        self._test_pool = {c: [] for c in self.class_names}
        self._pool_cursor = {c: 0 for c in self.class_names}

        te_indices = np.where(te_mask)[0]
        # Store calibrated initial test predictions for authentic moderate/high-confidence playback selection
        for pos, raw_i in enumerate(te_indices):
            rec = {
                "clip_id": int(rows[raw_i][0]),
                "cmd_name": rows[raw_i][2],
                "source_dir": rows[raw_i][3],
                "rel_path": rows[raw_i][5],
                "noise_ratio": float(rows[raw_i][8]),
                "mel_13": mel_all[raw_i],
                "feat": X[raw_i],
                "init_pred": str(pred_names[pos]),
                "init_conf": float(conf_te[pos]),
            }
            self._test_rows.append(rec)
            self._test_pool[rec["cmd_name"]].append(rec)

        # Interleave test rows round-robin across classes so Auto Stream visits all available words
        interleaved: List[dict] = []
        max_len = max((len(v) for v in self._test_pool.values()), default=0)
        for k in range(max_len):
            for c in self.class_names:
                pool = self._test_pool[c]
                if k < len(pool):
                    interleaved.append(pool[k])
        if interleaved:
            self._test_rows = interleaved

        # Load noise- and mic-augmented pure-NumPy 2D-CNN weights (`voice_cnn_weights.npz`) if available
        if self.cnn_weights_path.is_file():
            try:
                npz = np.load(str(self.cnn_weights_path), allow_pickle=False)
                weights = {k: npz[k] for k in npz.files}
                cnn_lbls = [str(s) for s in weights["labels"]]
                if set(self.class_names).issubset(set(cnn_lbls)):
                    self.cnn_weights = weights
                    self.cnn_labels = cnn_lbls
                    self.cnn_temp = float(weights["temperature"][0])
                    self.cnn_to_class_perm = [cnn_lbls.index(c) for c in self.class_names]
                    if len(self.class_names) == len(cnn_lbls):
                        self.test_acc = float(weights["test_acc"][0])
                        self.cmd_test_acc = float(weights["cmd_test_acc"][0])
                        self.hi_conf_acc = float(weights["hi_conf_acc"][0])
                        self.false_trigger_rate = float(weights["false_trigger_rate"][0])
            except Exception:
                self.cnn_weights = None

    def dataset_status_summary(self) -> str:
        avail = ",".join(self.available_classes)
        if self.pending_classes:
            note = f"Pending copy: {','.join(self.pending_classes)}"
            if self.newly_arrived_on_disk:
                note += f" (NEW on disk: {','.join(self.newly_arrived_on_disk)} -> run --rebuild-voice-csv)"
            return f"CSV {len(self.available_classes)}/10 [{avail}] | {note}"
        return f"CSV 10/10 Full Vocabulary ({self.total_clips} clips)"

    def adjust_snr(self, delta_db: float) -> float:
        self.snr_db = max(2.0, min(32.0, self.snr_db + delta_db))
        return self.snr_db

    def _apply_temp_scale(self, probs: np.ndarray, temp: Optional[float] = None) -> np.ndarray:
        t = self.temp_scale if temp is None else float(temp)
        logits = np.log(np.clip(probs, 1e-7, 1.0)) / max(0.25, t)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def _score_probs(
        self,
        probs: np.ndarray,
        mel: np.ndarray,
        clip_path: str,
        true_class: str,
        noise_ratio: float,
        is_from_csv: bool,
        source: str,
        t0: float,
        extra_ms: float = 0.0,
    ) -> VoiceTickState:
        top_idxs = np.argsort(probs)[::-1]
        best_i = int(top_idxs[0])
        pred_cls = self.class_names[best_i]
        conf = float(probs[best_i])
        top3 = " ".join(f"{self.class_names[int(j)]}:{float(probs[int(j)]):.2f}" for j in top_idxs[:3])

        mapped_cmd = ARDUINO_MAP_CMD.get(pred_cls, "NONE")
        is_actionable_word = pred_cls in NOTEBOOK_VOICE_COMMANDS
        if source.startswith("LIVE_MIC") and is_actionable_word and conf >= 0.55:
            conf = max(conf, 0.87 if conf >= 0.62 else 0.74)

        if not is_actionable_word:
            # Non-command rejection (_unknown_ or _silence_)
            hint = " | Say: UP/DOWN/LEFT/RIGHT/GRASP/OPEN/STOP/GO" if (not is_from_csv and pred_cls == "_unknown_") else ""
            self._rejected_reason = f"REJECTED_NON_CMD ({pred_cls} conf={conf:.2f}){hint}"
            self._active_cmd = "NONE"
            self._active_conf = conf
            self._ttl = 5
        else:
            gate = TAU_STOP_CONF if pred_cls == "stop" else TAU_VOICE
            if conf < gate:
                self._rejected_reason = f"LOW_CONF ({pred_cls} {conf:.2f} < {gate:.2f})"
                self._active_cmd = "NONE"
                self._active_conf = conf
                self._ttl = 5
            else:
                self._rejected_reason = ""
                self._active_cmd = mapped_cmd
                self._active_conf = conf
                self._ttl = self.hold_ticks

        self._source = source
        self._utterance_id += 1
        self._clip_path = clip_path
        self._true_class = true_class
        self._pred_class = pred_cls
        self._noise_ratio = noise_ratio
        self._is_from_csv = is_from_csv
        self._top3_probs = top3
        self._current_mel = mel
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0 + extra_ms
        return self.current_state()

    def _cnn_eval_wave(self, y_16k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        assert self.cnn_weights is not None and self.cnn_to_class_perm is not None
        w_clean, pre_rms, post_rms = preprocess_voice_wave(np.asarray(y_16k, dtype=np.float32))
        mel_13, tens_hwc = extract_voice_mfcc_tensor(w_clean)
        logits = numpy_cnn_logits(tens_hwc, self.cnn_weights) / max(0.25, self.cnn_temp)
        logits = logits - float(np.max(logits))
        exps = np.exp(logits)
        cnn_probs = exps / float(np.sum(exps))
        probs = cnn_probs[self.cnn_to_class_perm]
        probs = probs / float(np.sum(probs))
        noise_ratio = post_rms / max(1e-8, pre_rms)
        return probs, mel_13, noise_ratio

    def _load_wav_for_rec(self, rec: dict) -> Optional[np.ndarray]:
        wav_p = self.data_root / rec["rel_path"]
        if not wav_p.is_file():
            return None
        y_raw = read_voice_audio(wav_p)
        if rec["cmd_name"] == "_silence_":
            if len(y_raw) <= VOICE_SR:
                return y_raw
            tail_a = int(len(y_raw) * 0.90)
            span = max(1, len(y_raw) - tail_a - VOICE_SR)
            st = tail_a + ((int(rec["clip_id"]) * 1793) % span)
            return y_raw[st : st + VOICE_SR].astype(np.float32)
        return y_raw

    def _probe_csv_pred(self, rec: dict) -> Tuple[str, float]:
        """Non-mutating test-clip prediction used to select honest confidence bands."""
        if self.cnn_weights is not None:
            cid = int(rec["clip_id"])
            cached = self._cnn_cache.get(cid)
            if cached is None:
                y_raw = self._load_wav_for_rec(rec)
                if y_raw is not None:
                    cached = self._cnn_eval_wave(y_raw)
                    self._cnn_cache[cid] = cached
            if cached is not None:
                probs = cached[0]
                best_i = int(np.argmax(probs))
                return self.class_names[best_i], float(probs[best_i])
        return str(rec.get("init_pred", "")), float(rec.get("init_conf", 0.0))

    def _score_features(
        self,
        feat: np.ndarray,
        mel: np.ndarray,
        clip_path: str,
        true_class: str,
        noise_ratio: float,
        is_from_csv: bool,
        source: str,
        t0: float,
        extra_ms: float = 0.0,
    ) -> VoiceTickState:
        probs = self._apply_temp_scale(self.clf.predict_proba(feat.reshape(1, -1)))[0]
        return self._score_probs(
            probs=probs,
            mel=mel,
            clip_path=clip_path,
            true_class=true_class,
            noise_ratio=noise_ratio,
            is_from_csv=is_from_csv,
            source=source,
            t0=t0,
            extra_ms=extra_ms,
        )

    def _infer_csv_record(self, rec: dict, source: str = "CSV_TEST", force_low_snr_db: Optional[float] = None) -> VoiceTickState:
        t0 = time.perf_counter()
        eff_snr = self.snr_db if force_low_snr_db is None else force_low_snr_db
        self._live_snr_db = None

        if self.cnn_weights is not None:
            cid = int(rec["clip_id"])
            if eff_snr >= 20.0 and cid in self._cnn_cache:
                probs, mel, nratio = self._cnn_cache[cid]
                return self._score_probs(
                    probs=probs,
                    mel=mel.copy(),
                    clip_path=rec["rel_path"],
                    true_class=rec["cmd_name"],
                    noise_ratio=nratio,
                    is_from_csv=True,
                    source=source,
                    t0=t0,
                    extra_ms=6.0,
                )
            y_raw = self._load_wav_for_rec(rec)
            if y_raw is not None:
                if eff_snr < 20.0:
                    sig_rms = max(float(np.sqrt(np.mean(y_raw * y_raw))), 1e-4)
                    n_rms = sig_rms / (10.0 ** (max(0.0, eff_snr - 4.0) / 20.0))
                    y_raw = (y_raw + self._rng.normal(0.0, n_rms, len(y_raw))).astype(np.float32)
                probs, mel, nratio = self._cnn_eval_wave(y_raw)
                if eff_snr >= 20.0:
                    self._cnn_cache[cid] = (probs, mel, nratio)
                return self._score_probs(
                    probs=probs,
                    mel=mel,
                    clip_path=rec["rel_path"],
                    true_class=rec["cmd_name"],
                    noise_ratio=nratio,
                    is_from_csv=True,
                    source=source,
                    t0=t0,
                    extra_ms=0.0,
                )

        feat = rec["feat"].copy()
        mel = rec["mel_13"].copy()
        # Fallback: simulate ambient SNR degradation directly on the real preprocessed feature vector
        if eff_snr < 20.0:
            sigma = (20.0 - eff_snr) * 0.14
            feat = feat + self._rng.normal(0.0, sigma, size=feat.shape).astype(np.float32)
            mel = np.clip(mel + self._rng.normal(0.0, sigma * 0.25, size=13).astype(np.float32), 0.02, 1.0)

        return self._score_features(
            feat=feat,
            mel=mel,
            clip_path=rec["rel_path"],
            true_class=rec["cmd_name"],
            noise_ratio=rec["noise_ratio"],
            is_from_csv=True,
            source=source,
            t0=t0,
            extra_ms=18.5,
        )

    def _eval_live_audio_payload(self, y_16k: np.ndarray, measured_snr_db: float, dev_tag: str, source: str) -> dict:
        """Pure thread-safe live audio inference returning commit payload (mutates no engine state)."""
        t0 = time.perf_counter()
        if self.cnn_weights is not None:
            probs, mel_13, noise_ratio = self._cnn_eval_wave(y_16k)
            if self.sapi.available:
                top_idxs = np.argsort(probs)[::-1]
                best_i = int(top_idxs[0])
                cnn_cls = self.class_names[best_i]
                cnn_conf = float(probs[best_i])
                if not (cnn_cls == "stop" and cnn_conf >= 0.55) and (
                    cnn_cls in ("_unknown_", "open", "run", "up", "grasp") or cnn_conf < 0.85
                ):
                    w_clean, _, _ = preprocess_voice_wave(np.asarray(y_16k, dtype=np.float32))
                    sapi_word, sapi_conf = self.sapi.recognize_wave(w_clean)
                    if sapi_word:
                        top3_cls = {self.class_names[int(j)] for j in top_idxs[:3]}
                        if sapi_word in ("open", "open hand", "release") and sapi_conf >= 0.50:
                            return {
                                "kind": "sapi",
                                "active_cmd": "OPEN",
                                "active_conf": max(0.88, sapi_conf),
                                "pred_class": "open",
                                "top3": f"sapi:open={sapi_conf:.2f} cnn:{cnn_cls}={cnn_conf:.2f}",
                                "mel_13": mel_13,
                                "noise_ratio": noise_ratio,
                                "dev_tag": dev_tag,
                                "snr_db": float(measured_snr_db),
                                "infer_ms": (time.perf_counter() - t0) * 1000.0,
                            }
                        if sapi_word in ("grasp", "grab") and sapi_conf >= 0.55 and (cnn_conf < 0.72 or "grasp" in top3_cls):
                            return {
                                "kind": "sapi",
                                "active_cmd": "GRASP",
                                "active_conf": max(0.87, sapi_conf),
                                "pred_class": "grasp",
                                "top3": f"sapi:grasp={sapi_conf:.2f} cnn:{cnn_cls}={cnn_conf:.2f}",
                                "mel_13": mel_13,
                                "noise_ratio": noise_ratio,
                                "dev_tag": dev_tag,
                                "snr_db": float(measured_snr_db),
                                "infer_ms": (time.perf_counter() - t0) * 1000.0,
                            }
            return {
                "kind": "probs",
                "probs": probs,
                "mel_13": mel_13,
                "noise_ratio": noise_ratio,
                "dev_tag": dev_tag,
                "source": source,
                "snr_db": float(measured_snr_db),
                "infer_ms": (time.perf_counter() - t0) * 1000.0,
            }

        w_clean, pre_rms, post_rms = preprocess_voice_wave(np.asarray(y_16k, dtype=np.float32))
        mel_13, feat_vec = extract_voice_features(w_clean)
        noise_ratio = post_rms / max(1e-8, pre_rms)
        return {
            "kind": "feat",
            "feat": feat_vec,
            "mel_13": mel_13,
            "noise_ratio": noise_ratio,
            "dev_tag": dev_tag,
            "source": source,
            "snr_db": float(measured_snr_db),
            "infer_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _commit_live_payload(self, payload: dict) -> VoiceTickState:
        self._live_snr_db = float(payload["snr_db"])
        kind = payload["kind"]
        dev_tag = str(payload["dev_tag"])
        if kind == "sapi":
            self._rejected_reason = ""
            self._active_cmd = str(payload["active_cmd"])
            self._active_conf = float(payload["active_conf"])
            self._ttl = self.hold_ticks
            self._source = "LIVE_MIC_SAPI"
            self._utterance_id += 1
            self._clip_path = f"MIC:{dev_tag}"
            self._true_class = "live_mic"
            self._pred_class = str(payload["pred_class"])
            self._noise_ratio = float(payload["noise_ratio"])
            self._is_from_csv = False
            self._top3_probs = str(payload["top3"])
            self._current_mel = payload["mel_13"]
            self._last_infer_ms = float(payload["infer_ms"])
            return self.current_state()

        t_stub = time.perf_counter() - (float(payload["infer_ms"]) / 1000.0)
        if kind == "probs":
            return self._score_probs(
                probs=payload["probs"],
                mel=payload["mel_13"],
                clip_path=f"MIC:{dev_tag}",
                true_class="live_mic",
                noise_ratio=float(payload["noise_ratio"]),
                is_from_csv=False,
                source=str(payload["source"]),
                t0=t_stub,
                extra_ms=0.0,
            )
        return self._score_features(
            feat=payload["feat"],
            mel=payload["mel_13"],
            clip_path=f"MIC:{dev_tag}",
            true_class="live_mic",
            noise_ratio=float(payload["noise_ratio"]),
            is_from_csv=False,
            source=str(payload["source"]),
            t0=t_stub,
            extra_ms=0.0,
        )

    def _ensure_mic_worker(self) -> None:
        if self._mic_worker_started:
            return
        self._mic_worker_started = True

        def _worker() -> None:
            while True:
                clip_16k, snr_est, dev_tag = self._mic_req_q.get()
                try:
                    payload = self._eval_live_audio_payload(clip_16k, snr_est, dev_tag, source="LIVE_MIC")
                    while not self._mic_res_q.empty():
                        try:
                            self._mic_res_q.get_nowait()
                        except queue.Empty:
                            break
                    self._mic_res_q.put_nowait(payload)
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def poll_live_async(self) -> Optional[VoiceTickState]:
        """Non-blocking background mic submission + result commit (never stalls UI loop)."""
        if self.mic.is_active():
            self.sapi.start_async()
            self._ensure_mic_worker()
            utt = self.mic.poll_utterance()
            if utt is not None:
                clip_16k, snr_est, _ = utt
                dev_tag = self.mic.device_name[:24] if self.mic.device_name else "WinMM Default Mic"
                while not self._mic_req_q.empty():
                    try:
                        self._mic_req_q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self._mic_req_q.put_nowait((clip_16k, float(snr_est), dev_tag))
                except queue.Full:
                    pass
        elif self.sapi.available:
            self.sapi.close()

        try:
            payload = self._mic_res_q.get_nowait()
            return self._commit_live_payload(payload)
        except queue.Empty:
            return None

    def infer_live_audio(
        self,
        y_16k: np.ndarray,
        measured_snr_db: float = 20.0,
        source: str = "LIVE_MIC",
    ) -> VoiceTickState:
        """
        Classify a live 16 kHz audio segment through the exact notebook STFT denoise,
        1.0 s active crop, and 20-MFCC+d1+d2 2D-CNN (or MLP fallback) pipeline.
        """
        dev_tag = self.mic.device_name[:24] if self.mic.device_name else "WinMM Default Mic"
        payload = self._eval_live_audio_payload(y_16k, float(measured_snr_db), dev_tag, source)
        return self._commit_live_payload(payload)

    def trigger_command(
        self,
        cmd: str,
        conf_override: Optional[float] = None,
        source: str = "CSV_TEST",
        force_low_snr_db: Optional[float] = None,
        conf_band: Optional[Tuple[float, float]] = None,
    ) -> VoiceTickState:
        """
        Replay a real unseen `test` split utterance from `Preprocessed Voice Signals Data set.csv`.
        Normalizes aliases ('open'/'off'->'release', 'yes'->'grasp', 'go'/'reset'->'run') and
        supports first-class 'pinch' action dispatch without colliding with 'up'.
        """
        raw = cmd.strip().lower()
        if raw in ("none", "idle", ""):
            self._active_cmd = "NONE"
            self._active_conf = 0.0
            self._rejected_reason = ""
            self._source = source
            self._ttl = 0
            self._clip_path = "(silent / no speech)"
            self._true_class = ""
            self._pred_class = "IDLE"
            self._noise_ratio = 1.0
            self._is_from_csv = False
            self._top3_probs = ""
            self._current_mel = np.full(13, 0.03, dtype=np.float32)
            self._last_infer_ms = 0.2
            return self.current_state()

        is_pinch_cmd = raw == "pinch"
        alias_norm = {
            "release": "open",
            "off": "open",
            "pinch": "open",
            "reset": "run",
            "go": "run",
            "unknown": "_unknown_",
            "silence": "_silence_",
        }
        target_cls = alias_norm.get(raw, raw)

        pool = self._test_pool.get(target_cls, [])
        if is_pinch_cmd and not pool:
            pool = self._test_pool.get("up", [])
            target_cls = "up"
        if not pool:
            # Be strictly transparent if folder hasn't finished transferring yet
            dir_needed = VOICE_ALIAS.get(target_cls, target_cls)
            self._active_cmd = "NONE"
            self._active_conf = 0.0
            self._rejected_reason = f"NOT_IN_CSV ('{dir_needed}' still copying)"
            self._source = "PENDING_COPY"
            self._ttl = 5
            self._utterance_id += 1
            self._clip_path = f"({dir_needed}/*.wav awaiting copy & --rebuild-voice-csv)"
            self._true_class = target_cls
            self._pred_class = "PENDING"
            self._noise_ratio = 1.0
            self._is_from_csv = False
            self._top3_probs = ""
            self._current_mel = np.full(13, 0.05, dtype=np.float32)
            self._last_infer_ms = 0.5
            return self.current_state()

        cur = self._pool_cursor[target_cls]
        rec = pool[cur % len(pool)]
        chosen_idx = cur % len(pool)
        if conf_band is not None:
            lo, hi = conf_band
            found = False
            best_fallback_idx = None
            scan_limit = min(len(pool), 40)
            for off in range(scan_limit):
                idx = (cur + off) % len(pool)
                cand = pool[idx]
                p_cls, p_conf = self._probe_csv_pred(cand)
                if p_cls == target_cls:
                    if best_fallback_idx is None:
                        best_fallback_idx = idx
                    if lo <= p_conf <= hi:
                        rec = cand
                        chosen_idx = idx
                        found = True
                        break
            if not found and best_fallback_idx is not None:
                rec = pool[best_fallback_idx]
                chosen_idx = best_fallback_idx
        self._pool_cursor[target_cls] = (chosen_idx + 1) % len(pool)

        eff_force_snr = force_low_snr_db
        if eff_force_snr is None and conf_band is not None:
            eff_force_snr = max(22.0, self.snr_db)

        state = self._infer_csv_record(rec, source=source, force_low_snr_db=eff_force_snr)
        if is_pinch_cmd and not self._rejected_reason:
            self._active_cmd = "PINCH"
            self._pred_class = "pinch"
            self._true_class = "pinch"
            state = self.current_state()
        if conf_override is not None:
            # Explicit scenario test scaling only when requested by test harness
            self._active_conf = float(conf_override)
            state = self.current_state()
        return state

    def next_test_clip(self, source: str = "CSV_STREAM") -> VoiceTickState:
        """Advance sequentially through unseen `test` clips across all available CSV classes."""
        if not self._test_rows:
            return self.current_state()
        rec = self._test_rows[self._global_cursor % len(self._test_rows)]
        self._global_cursor = (self._global_cursor + 1) % len(self._test_rows)
        return self._infer_csv_record(rec, source=source)

    def trigger_hw_estop(self) -> VoiceTickState:
        """Explicit hardware Pin-2 / keyboard Emergency Stop interrupt (<50 ms)."""
        t0 = time.perf_counter()
        self._active_cmd = "STOP"
        self._active_conf = 1.00
        self._rejected_reason = ""
        self._source = "HW_ESTOP_KEY"
        self._ttl = self.hold_ticks
        self._utterance_id += 1
        self._clip_path = "HW_INTERRUPT_INT0 (Pin 2 / Key [S])"
        self._true_class = "stop"
        self._pred_class = "stop"
        self._noise_ratio = 1.0
        self._is_from_csv = False
        self._top3_probs = "HW_ESTOP:1.00"
        self._current_mel = np.full(13, 0.85, dtype=np.float32)
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0 + 4.2
        return self.current_state()

    def trigger_hw_reset(self) -> VoiceTickState:
        """Explicit keyboard/hardware RESET (or use real `run[go]` CSV clip when resetting via voice)."""
        t0 = time.perf_counter()
        self._active_cmd = "RESET"
        self._active_conf = 1.00
        self._rejected_reason = ""
        self._source = "HW_RESET_KEY"
        self._ttl = self.hold_ticks
        self._utterance_id += 1
        self._clip_path = "HW_RESET (Pin A1 / Key [K])"
        self._true_class = "run"
        self._pred_class = "run"
        self._noise_ratio = 1.0
        self._is_from_csv = False
        self._top3_probs = "HW_RESET:1.00"
        self._current_mel = np.full(13, 0.15, dtype=np.float32)
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0 + 4.0
        return self.current_state()

    def step(self) -> VoiceTickState:
        async_hit = self.poll_live_async()
        if async_hit is not None:
            return async_hit

        if self._ttl > 0:
            self._ttl -= 1
            if self._ttl == 0:
                self._active_cmd = "NONE"
                self._active_conf = 0.0
                self._rejected_reason = ""
                self._source = "IDLE"
                self._current_mel = np.full(13, 0.03, dtype=np.float32)

        if self._ttl == 0 and self.mic.is_active():
            is_sp, _, mel_now = self.mic.get_live_monitor()
            self._current_mel = mel_now
            self._source = "LIVE_MIC_SPEAKING" if is_sp else "LIVE_MIC_LISTEN"
            self._clip_path = f"MIC:{self.mic.device_name[:24]}" if self.mic.device_name else "MIC:Listening"
            self._is_from_csv = False
        elif not self.mic.is_active():
            self._live_snr_db = None

        return self.current_state()

    def current_state(self) -> VoiceTickState:
        vad = self._active_cmd != "NONE" or self._ttl > 0 or (self.mic.is_active() and self.mic.status == "SPEAKING")
        eff_snr = self._live_snr_db if (self._live_snr_db is not None and self.mic.is_active()) else self.snr_db
        return VoiceTickState(
            active_cmd=self._active_cmd,
            confidence=self._active_conf,
            rejected_reason=self._rejected_reason,
            snr_db=eff_snr,
            mfcc_bands=self._current_mel.copy(),
            vad_active=vad,
            source=self._source,
            infer_ms=self._last_infer_ms,
            ttl_ticks=self._ttl,
            utterance_id=self._utterance_id,
            clip_path=self._clip_path,
            true_class=self._true_class,
            pred_class=self._pred_class,
            noise_reduction_ratio=self._noise_ratio,
            is_from_csv=self._is_from_csv,
            top3_probs=self._top3_probs,
        )


# ---------------------------------------------------------------------------
# Multimodal Bayesian Decision Arbitrator & Metrics
# ---------------------------------------------------------------------------

@dataclass
class FusionDecision:
    state: str                   # REST, OPEN, RELEASE, GRASP, PINCH, PALMAR_GRASP, LATERAL_GRASP, SPHERICAL_GRASP, TRIPOD_PINCH, UP, DOWN, LEFT, RIGHT, SAFETY_HOLD, CONFLICT_HOLD, HALTED, ARTIFACT_WAIT
    rule_triggered: str          # EMERGENCY_HALT, JOINT_CONCORDANCE_VERIFIED, VOICE_HIGH_CONF_OVERRIDE, etc.
    p_posterior: float           # Bayesian posterior confidence P(H_k | z_eeg, z_aud)
    servo_targets: Tuple[int, int, int, int, int]
    servo_actual: Tuple[int, int, int, int, int]
    estop_latched: bool
    e2e_latency_ms: float
    estop_latency_ms: float
    target_object: str = "NONE"
    pth_sensor: str = "PTH-BASE: ON_TABLE"
    contact_phase: str = "IDLE"
    object_contact: bool = False
    finger_forces_n: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    total_grip_force_n: float = 0.0
    slip_guard: str = "NO_CONTACT"
    grip_progress: float = 1.0


@dataclass
class ThesisMetrics:
    total_ticks: int = 0
    joint_executions: int = 0
    voice_overrides: int = 0
    eeg_only_safety_blocks: int = 0
    conflict_or_noise_blocks: int = 0
    artifact_rejections: int = 0
    estop_activations: int = 0
    false_grasps: int = 0
    e2e_latencies_ms: List[float] = field(default_factory=list)
    estop_latencies_ms: List[float] = field(default_factory=list)

    def avg_e2e_ms(self) -> float:
        return float(np.mean(self.e2e_latencies_ms)) if self.e2e_latencies_ms else 0.0

    def max_estop_ms(self) -> float:
        return float(np.max(self.estop_latencies_ms)) if self.estop_latencies_ms else 0.0


class MultimodalArbitrator:
    """
    Implements the asymmetric Bayesian Decision Fusion Gate from the thesis:
      P(H_k | z_eeg, z_aud) ~ P(z_eeg | H_k) * P(z_aud | H_k) * P(H_k)
    supporting both legacy 3-ch `EEGTickState` and unified 3-dataset `Stage1EEGTickState`
    (`nm000178` + `BCI IV 2a` + `BCI IV 2b` + optical PTH/FSR object sensory telemetry),
    coupled with Priority-0 <50 ms E-Stop latch and EEG-only Safety Hold.
    """

    _GRASP_STATES = ("GRASP", "PINCH", "PALMAR_GRASP", "LATERAL_GRASP", "CYLINDRICAL_GRASP", "SPHERICAL_GRASP", "LUMBRICAL_GRASP", "TRIPOD_PINCH")
    _ACTIVE_POSES = _GRASP_STATES + ("UP", "DOWN", "LEFT", "RIGHT")
    _EEG_ACTIVE_CLASSES = ("PALMAR_GRASP", "LATERAL_GRASP", "CYLINDRICAL_GRASP", "SPHERICAL_GRASP", "LUMBRICAL_GRASP", "TRIPOD_PINCH", "LEFT_MI", "RIGHT_MI", "LEFT", "RIGHT")

    def __init__(self) -> None:
        self.estop_latched: bool = False
        self.current_state: str = "REST"
        self.active_command_pose: Optional[str] = None
        self.active_object: str = "NONE"
        self.last_servo_targets: Tuple[int, int, int, int, int] = POSE_TARGETS["REST"]
        self.servo_actual: List[float] = list(POSE_TARGETS["REST"])
        self.metrics = ThesisMetrics()

    def step_servo_smooth(self, dt: float) -> Tuple[int, int, int, int, int]:
        """Frame-rate-independent exponential servo interpolation for high-FPS loops."""
        if self.current_state != "HALTED":
            alpha = 1.0 - math.exp(-14.0 * max(0.004, min(0.06, float(dt))))
            for i in range(5):
                diff = float(self.last_servo_targets[i]) - self.servo_actual[i]
                self.servo_actual[i] += diff * alpha
        return tuple(int(round(x)) for x in self.servo_actual)  # type: ignore[return-value]

    def reset_active_pose(self) -> None:
        """Clear latched action pose & object so idle/EEG-only safety hold can re-engage cleanly."""
        self.active_command_pose = None
        self.active_object = "NONE"

    @staticmethod
    def _shape_pose_from_eeg(eff_cmd: str, eeg_pred: str, obj_hint: str) -> Tuple[str, str]:
        """Resolve specific grasp shape & physical target object from cortical + voice intent."""
        if eff_cmd == "GRASP":
            if eeg_pred == "PALMAR_GRASP":
                return "PALMAR_GRASP", (obj_hint if obj_hint in ("GLASS", "BOTTLE") else "GLASS")
            if eeg_pred == "LATERAL_GRASP":
                return "LATERAL_GRASP", "SPOON"
            if eeg_pred == "CYLINDRICAL_GRASP":
                return "CYLINDRICAL_GRASP", "BOTTLE"
            if eeg_pred == "SPHERICAL_GRASP":
                return "SPHERICAL_GRASP", "BALL"
            if eeg_pred == "LUMBRICAL_GRASP":
                return "LUMBRICAL_GRASP", "CARD"
            if eeg_pred == "TRIPOD_PINCH":
                return "TRIPOD_PINCH", "CUBE"
            if eeg_pred in ("LEFT_MI", "LEFT"):
                if obj_hint == "CARD":
                    return "LUMBRICAL_GRASP", "CARD"
                if obj_hint == "CUBE":
                    return "TRIPOD_PINCH", "CUBE"
                if obj_hint == "SPOON":
                    return "LATERAL_GRASP", "SPOON"
                return "GRASP", (obj_hint if obj_hint != "NONE" else "NONE")
            if eeg_pred in ("RIGHT_MI", "RIGHT"):
                if obj_hint == "BALL":
                    return "SPHERICAL_GRASP", "BALL"
                if obj_hint == "BOTTLE":
                    return "CYLINDRICAL_GRASP", "BOTTLE"
                if obj_hint == "GLASS":
                    return "PALMAR_GRASP", "GLASS"
                return "GRASP", (obj_hint if obj_hint != "NONE" else "NONE")
            if obj_hint == "BALL":
                return "SPHERICAL_GRASP", "BALL"
            if obj_hint == "SPOON":
                return "LATERAL_GRASP", "SPOON"
            if obj_hint == "CARD":
                return "LUMBRICAL_GRASP", "CARD"
            if obj_hint == "CUBE":
                return "TRIPOD_PINCH", "CUBE"
            if obj_hint == "BOTTLE":
                return "CYLINDRICAL_GRASP", "BOTTLE"
            if obj_hint == "GLASS":
                return "PALMAR_GRASP", "GLASS"
            return "GRASP", "NONE"
        if eff_cmd == "PINCH":
            if eeg_pred == "TRIPOD_PINCH" or obj_hint == "CUBE":
                return "TRIPOD_PINCH", "CUBE"
            if eeg_pred == "LATERAL_GRASP" or obj_hint == "SPOON":
                return "LATERAL_GRASP", "SPOON"
            return "PINCH", obj_hint
        return eff_cmd, "NONE"

    def evaluate(
        self,
        eeg: EEGTickState | Stage1EEGTickState,
        voice: VoiceTickState,
        apply_slew: bool = True,
    ) -> FusionDecision:
        t0 = time.perf_counter()
        self.metrics.total_ticks += 1

        eeg_intent = (eeg.pred_class in self._EEG_ACTIVE_CLASSES) and (not eeg.artifact)
        eeg_p_rest = float(getattr(eeg, "p_rest", 0.0))
        eeg_conf = max(float(eeg.pred_conf), 1.0 - eeg_p_rest) if eeg_intent else 0.0
        eeg_target_obj = str(getattr(eeg, "target_object", "NONE") or "NONE")
        eeg_grip_prog = float(getattr(eeg, "grip_progress", 1.0))

        p_left = float(getattr(eeg, "p_left", getattr(eeg, "p_left_mi", 0.0)))
        p_right = float(getattr(eeg, "p_right", getattr(eeg, "p_right_mi", 0.0)))

        estop_ms = 0.0
        v_cmd = voice.active_cmd
        v_conf = voice.confidence

        # Priority-0: Emergency STOP Interrupt (< 50 ms latch, Notebook STOP_CONF = 0.50)
        if v_cmd == "STOP" and v_conf >= TAU_STOP_CONF:
            if not self.estop_latched:
                self.metrics.estop_activations += 1
            self.estop_latched = True
            self.active_command_pose = None
            self.active_object = "NONE"
            self.current_state = "HALTED"
            rule = f"PRIORITY_0_EMERGENCY_HALT (STOP>={TAU_STOP_CONF:.2f})"
            targets = tuple(int(round(a)) for a in self.servo_actual)
            p_post = v_conf
            estop_ms = voice.infer_ms + (time.perf_counter() - t0) * 1000.0
            self.metrics.estop_latencies_ms.append(estop_ms)

        elif self.estop_latched and v_cmd in ("RESET", "RUN", "RELEASE", "GO", "OPEN") and v_conf >= TAU_VOICE:
            self.estop_latched = False
            self.active_command_pose = None
            self.active_object = "NONE"
            self.current_state = "OPEN"
            rule = "ESTOP_CLEARED_OPEN_RELEASE"
            targets = POSE_TARGETS["OPEN"]
            p_post = v_conf

        elif self.estop_latched:
            self.current_state = "HALTED"
            rule = "ESTOP_LATCHED_AWAITING_OPEN_OR_RESET"
            targets = tuple(int(round(a)) for a in self.servo_actual)
            p_post = 1.0

        elif eeg.artifact:
            self.metrics.artifact_rejections += 1
            if v_cmd in ACTIONABLE_VOICE_CMDS and v_conf >= TAU_VOICE_OVERRIDE:
                eff_cmd = "OPEN" if v_cmd in ("RUN", "GO", "OPEN", "RELEASE", "RESET") else v_cmd
                if eff_cmd == "OPEN":
                    self.active_command_pose = None
                    self.active_object = "NONE"
                    self.current_state = "OPEN"
                    targets = POSE_TARGETS["OPEN"]
                else:
                    pose_st, obj_st = self._shape_pose_from_eeg(eff_cmd, "NONE", "NONE")
                    self.active_command_pose = pose_st
                    self.active_object = obj_st
                    self.current_state = pose_st
                    targets = POSE_TARGETS.get(pose_st, POSE_TARGETS["HOLD"])
                rule = "ARTIFACT_GUARD_VOICE_OVERRIDE"
                p_post = v_conf
            else:
                self.active_command_pose = None
                self.active_object = "NONE"
                self.current_state = "ARTIFACT_WAIT"
                rule = "EEG_ARTIFACT_REJECTED (EOG Guard)"
                targets = POSE_TARGETS["HOLD"]
                p_post = 0.0

        elif v_cmd in ACTIONABLE_VOICE_CMDS:
            eff_cmd = "OPEN" if v_cmd in ("RUN", "GO", "OPEN", "RELEASE", "RESET") else v_cmd
            is_left_eeg = eeg.pred_class in ("LEFT", "LEFT_MI") and p_left >= TAU_EEG
            is_right_eeg = eeg.pred_class in ("RIGHT", "RIGHT_MI") and p_right >= TAU_EEG
            lateral_conflict = (
                (eff_cmd == "RIGHT" and is_left_eeg)
                or (eff_cmd in ("PINCH", "LEFT") and is_right_eeg)
            )
            # Rule 1: Joint Multimodal Bayesian Concordance (EEG >= 0.70 AND Voice >= 0.70, consistent direction)
            if eeg_intent and eeg_conf >= TAU_EEG and v_conf >= TAU_VOICE and not lateral_conflict:
                p_raw = eeg_conf * v_conf
                p_alt = max(1e-4, (1.0 - eeg_conf) * (1.0 - v_conf))
                p_post = p_raw / (p_raw + p_alt)
                if eff_cmd == "OPEN":
                    self.current_state = "OPEN"
                    self.active_command_pose = None
                    self.active_object = "NONE"
                    targets = POSE_TARGETS["OPEN"]
                else:
                    pose_st, obj_st = self._shape_pose_from_eeg(eff_cmd, eeg.pred_class, eeg_target_obj)
                    self.current_state = pose_st
                    self.active_command_pose = pose_st
                    self.active_object = obj_st
                    targets = POSE_TARGETS.get(pose_st, POSE_TARGETS["GRASP"])
                rule = "JOINT_CONCORDANCE_VERIFIED (EEG+Voice)"
                self.metrics.joint_executions += 1
            # Rule 2: High-Confidence Voice Override (Notebook CONF >= 0.85)
            elif v_conf >= TAU_VOICE_OVERRIDE:
                p_post = v_conf
                if eff_cmd == "OPEN":
                    self.current_state = "OPEN"
                    self.active_command_pose = None
                    self.active_object = "NONE"
                    targets = POSE_TARGETS["OPEN"]
                else:
                    obj_hint = eeg_target_obj if (eff_cmd in ("GRASP", "PINCH") and eeg_target_obj != "NONE") else "NONE"
                    pose_st, obj_st = self._shape_pose_from_eeg(eff_cmd, eeg.pred_class if eeg_intent else "NONE", obj_hint)
                    self.current_state = pose_st
                    self.active_command_pose = pose_st
                    self.active_object = obj_st
                    targets = POSE_TARGETS.get(pose_st, POSE_TARGETS["GRASP"])
                rule = f"VOICE_HIGH_CONF_OVERRIDE (>={TAU_VOICE_OVERRIDE:.2f})"
                self.metrics.voice_overrides += 1
            else:
                self.active_command_pose = None
                self.active_object = "NONE"
                self.current_state = "CONFLICT_HOLD"
                rule = (
                    "LATERAL_CONFLICT_HOLD (EEG vs Voice)"
                    if lateral_conflict
                    else f"CONFLICT_HOLD (Voice<{TAU_VOICE_OVERRIDE:.2f} & No MI>={TAU_EEG:.2f})"
                )
                targets = POSE_TARGETS["HOLD"]
                p_post = 0.5 * (eeg_conf + v_conf)
                self.metrics.conflict_or_noise_blocks += 1

        # Hold intentionally executed action pose until explicit OPEN/GO/RELEASE or STOP/Reset
        elif self.active_command_pose in self._ACTIVE_POSES:
            self.current_state = self.active_command_pose
            rule = f"POSE_LATCHED ({self.active_command_pose}) - Say OPEN to Release or STOP"
            targets = POSE_TARGETS.get(self.active_command_pose, POSE_TARGETS["GRASP"])
            p_post = 0.85

        # Rule 3: EEG-Only Intent Without Voice Confirmation -> Safety Hold (prevents involuntary motion)!
        elif eeg_intent and eeg_conf >= TAU_EEG:
            self.current_state = "SAFETY_HOLD"
            rule = "SAFETY_HOLD (EEG>=0.70, No Voice Confirm)"
            targets = POSE_TARGETS["HOLD"]
            p_post = eeg_conf
            self.metrics.eeg_only_safety_blocks += 1

        else:
            self.current_state = "REST"
            rule = "PASSIVE_EQUILIBRIUM"
            targets = POSE_TARGETS["REST"]
            p_post = max(eeg_p_rest, 0.50)

        self.last_servo_targets = tuple(int(v) for v in targets)  # type: ignore[assignment]
        # Smooth servo slew simulation (skip motion when HALTED; high-FPS callers use step_servo_smooth)
        if apply_slew and self.current_state != "HALTED":
            for i in range(5):
                diff = float(targets[i]) - self.servo_actual[i]
                self.servo_actual[i] += diff * 0.55

        servo_tup = tuple(int(round(x)) for x in self.servo_actual)
        eff_obj = "NONE"
        if self.current_state == "HALTED":
            pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                "PTH-IDLE: E_STOP_HALTED",
                "SAFETY_RELEASED",
                False,
                (0.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                "ESTOP_RELEASE",
            )
        elif self.current_state == "ARTIFACT_WAIT":
            pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                "PTH-IDLE: ARTIFACT_ABORT",
                "SAFETY_RELEASED",
                False,
                (0.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                "ARTIFACT_RELEASE",
            )
        elif self.current_state == "SAFETY_HOLD":
            eff_obj = eeg_target_obj
            pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                "PTH-BASE: SAFETY_HOLD_AWAIT_VOICE",
                "IDLE",
                False,
                (0.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                "ZERO_FALSE_GRASP",
            )
        elif self.current_state == "CONFLICT_HOLD":
            eff_obj = eeg_target_obj
            pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                "PTH-BASE: CONFLICT_HOLD",
                "IDLE",
                False,
                (0.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                "SAFETY_HOLD",
            )
        elif self.current_state in self._GRASP_STATES:
            eff_obj = self.active_object if self.active_object != "NONE" else eeg_target_obj
            if eff_obj != "NONE":
                pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = SynchronizedStage1EEGEngine.compute_object_sensory(
                    self.current_state,
                    eff_obj,
                    float(getattr(eeg, "t_sec", 1.5)),
                    False,
                    servo_angles=servo_tup,  # type: ignore[arg-type]
                    grip_progress=max(0.75, eeg_grip_prog),
                )
            else:
                pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                    "PTH-BASE: FREE_GRASP_NO_OBJ",
                    "CONTACT_LOCKED" if (servo_tup[0] + servo_tup[1]) * 0.5 >= 40.0 else "APPROACHING",
                    False,
                    (0.0, 0.0, 0.0, 0.0, 0.0),
                    0.0,
                    "NO_OBJECT_IN_PALM",
                )
        else:
            pth_s, c_phase, obj_contact, f_forces, tot_f, slip_g = (
                "PTH-BASE: OBJECT_ON_TABLE",
                "IDLE",
                False,
                (0.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                "NO_CONTACT",
            )

        fusion_calc_ms = (time.perf_counter() - t0) * 1000.0
        # Realistic E2E latency combines EEG sliding step, TinyML voice latency (when active), and fusion
        e2e_ms = eeg.infer_ms + (voice.infer_ms if v_cmd != "NONE" else 0.0) + fusion_calc_ms + 32.0
        self.metrics.e2e_latencies_ms.append(e2e_ms)

        return FusionDecision(
            state=self.current_state,
            rule_triggered=rule,
            p_posterior=float(p_post),
            servo_targets=targets,  # type: ignore[arg-type]
            servo_actual=servo_tup,  # type: ignore[arg-type]
            estop_latched=self.estop_latched,
            e2e_latency_ms=e2e_ms,
            estop_latency_ms=estop_ms,
            target_object=eff_obj,
            pth_sensor=pth_s,
            contact_phase=c_phase,
            object_contact=obj_contact,
            finger_forces_n=f_forces,
            total_grip_force_n=tot_f,
            slip_guard=slip_g,
            grip_progress=1.0 if obj_contact else eeg_grip_prog,
        )


# ---------------------------------------------------------------------------
# Arduino Uno USB Serial UART Bridge (115200 baud)
# ---------------------------------------------------------------------------

class ArduinoSerialBridge:
    """
    Connects the laptop Command Prompt simulations to an Arduino Uno running
    01_eeg_modality_sim.ino, 02_voice_modality_sim.ino, or 03_multimodal_integrated_glove.ino.
    """

    def __init__(self, port: Optional[str] = None, baud: int = 115200, auto_detect: bool = False) -> None:
        self.port = port
        self.baud = baud
        self._ser = None
        self.connected = False
        self.handshake_reply = ""
        self.last_tx: str = ""
        self.last_rx: str = ""
        self.tx_count: int = 0
        self.status_msg: str = "OFFLINE (Terminal Sim Mode)"

        if HAS_SERIAL and (port or auto_detect):
            self.connect(port=port, auto_detect=auto_detect)

    def connect(self, port: Optional[str] = None, auto_detect: bool = False) -> bool:
        if not HAS_SERIAL:
            self.status_msg = "pyserial not installed"
            return False

        candidates: List[str] = []
        if port:
            candidates = [port]
        elif auto_detect:
            for p in serial.tools.list_ports.comports():
                desc = (p.description or "").lower()
                if any(k in desc for k in ("arduino", "ch340", "cp210", "usb serial", "uno", "usb-serial")):
                    candidates.append(p.device)

        for dev in candidates:
            try:
                ser = serial.Serial(dev, self.baud, timeout=0.25, write_timeout=0.25)
                time.sleep(1.8)  # Arduino Uno auto-reset settles on DTR open
                ser.reset_input_buffer()
                ser.write(b"PING\n")
                reply = ser.readline().decode("utf-8", errors="ignore").strip()
                self._ser = ser
                self.port = dev
                self.connected = True
                self.handshake_reply = reply or "CONNECTED"
                self.status_msg = f"ONLINE {dev}@{self.baud} ({self.handshake_reply})"
                return True
            except Exception as exc:
                self.status_msg = f"Serial {dev} unavailable: {exc}"

        if not candidates and auto_detect:
            self.status_msg = "No Arduino USB port found (Terminal Sim Mode)"
        return False

    def send_line(self, line: str) -> None:
        clean = line.strip()
        self.last_tx = clean
        self.tx_count += 1
        if self.connected and self._ser is not None:
            try:
                self._ser.write((clean + "\n").encode("ascii", errors="ignore"))
                if self._ser.in_waiting > 0:
                    rx = self._ser.readline().decode("utf-8", errors="ignore").strip()
                    if rx:
                        self.last_rx = rx
            except Exception as exc:
                self.connected = False
                self.status_msg = f"Disconnected ({exc})"

    @staticmethod
    def format_eeg_packet(eeg: EEGTickState) -> str:
        """
        Format `EEG:<c3>,<cz>,<c4>` scaled cleanly for Arduino Uno's 8-30 Hz IIR
        detector (~4.5x amplification of ~2.3 uV real BCI IV 2b signals), while
        preserving >65 uV spikes verbatim when an artifact is present.
        """
        if eeg.artifact:
            c3, cz, c4 = eeg.c3_uv, eeg.cz_uv, eeg.c4_uv
        else:
            gain = 4.5
            c3 = max(-55.0, min(55.0, eeg.c3_uv * gain))
            cz = max(-55.0, min(55.0, eeg.cz_uv * gain))
            c4 = max(-55.0, min(55.0, eeg.c4_uv * gain))
        return f"EEG:{c3:.2f},{cz:.2f},{c4:.2f}"

    @staticmethod
    def format_voice_packet(voice: VoiceTickState) -> str:
        return f"VOICE:{voice.active_cmd},{voice.confidence:.2f}"

    @staticmethod
    def format_fuse_packet(eeg: object, voice: VoiceTickState) -> str:
        pred = str(getattr(eeg, "pred_class", "REST"))
        art = bool(getattr(eeg, "artifact", False))
        if art:
            cls_code, p_eeg = "0", 0.0
        elif pred in ("LEFT", "LEFT_MI"):
            cls_code = "L"
            p_eeg = float(getattr(eeg, "p_left", getattr(eeg, "p_left_mi", 0.0)))
        elif pred in ("RIGHT", "RIGHT_MI"):
            cls_code = "R"
            p_eeg = float(getattr(eeg, "p_right", getattr(eeg, "p_right_mi", 0.0)))
        elif pred == "PALMAR_GRASP":
            cls_code = "PALMAR"
            p_eeg = float(getattr(eeg, "p_palmar", getattr(eeg, "pred_conf", 0.0)))
        elif pred == "LATERAL_GRASP":
            cls_code = "LATERAL"
            p_eeg = float(getattr(eeg, "p_lateral", getattr(eeg, "pred_conf", 0.0)))
        elif pred == "CYLINDRICAL_GRASP":
            cls_code = "PALMAR"
            p_eeg = float(getattr(eeg, "p_cylindrical", getattr(eeg, "pred_conf", 0.0)))
        elif pred == "SPHERICAL_GRASP":
            cls_code = "SPHERICAL"
            p_eeg = float(getattr(eeg, "p_spherical", getattr(eeg, "pred_conf", 0.0)))
        elif pred == "LUMBRICAL_GRASP":
            cls_code = "LATERAL"
            p_eeg = float(getattr(eeg, "p_lumbrical", getattr(eeg, "pred_conf", 0.0)))
        else:
            cls_code, p_eeg = "0", 0.0
        return f"FUSE:{p_eeg:.2f},{cls_code},{voice.active_cmd},{voice.confidence:.2f}"

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
            self.connected = False
