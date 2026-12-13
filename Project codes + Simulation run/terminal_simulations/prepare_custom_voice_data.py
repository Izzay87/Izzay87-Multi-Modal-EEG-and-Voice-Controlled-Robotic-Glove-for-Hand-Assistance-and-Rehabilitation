"""
Segment multi-utterance custom recordings from `Voice Signals Data Set/voice data/`
into clean 1.0 s 16 kHz mono WAV utterances under `Voice Signals Data Set/custom_voice_segmented/`
with speaker/recording-disjoint train/val/test splits (`splits.json`).

Usage:
  python terminal_simulations\\prepare_custom_voice_data.py
  python terminal_simulations\\prepare_custom_voice_data.py --wav-cache <dir>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

SR = 16000
TARGET_LEN = SR  # 1.0 second = 16,000 samples

# Verified manifest for the 64 WhatsApp Audio `.aac` recordings in `Voice Signals Data Set/voice data/`.
# Value is `(label, drop_last_n_segments)` or `None` to skip byte-identical duplicates / noisy clips.
VOICE_DATA_MANIFEST: Dict[str, Optional[Tuple[str, int]]] = {
    "WhatsApp Audio 2026-12-02 at 10.47.36 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 10.47.48 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 10.52.41 PM.aac": ("down", 1),  # trailing stray "up" dropped
    "WhatsApp Audio 2026-12-02 at 10.56.19 PM (1).aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 10.56.19 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.56.20 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.57.06 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 10.58.37 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.58.44 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.25 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.48 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.53 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.53 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.54 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.54 PM (2).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 10.59.54 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.51 PM (1).aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.51 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.52 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.52 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.53 PM (1).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.53 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.54 PM (1).aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.54 PM (2).aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.54 PM (3).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.54 PM.aac": None,  # byte-identical duplicate of 11.00.54 PM (1)
    "WhatsApp Audio 2026-12-02 at 11.00.55 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.55 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.00.56 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.00 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.01 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.02 PM (1).aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.02 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.03 PM (1).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.03 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.04 PM (1).aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.04 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.05 PM (1).aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.05 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.06 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.07 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.07 PM (2).aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.07 PM.aac": None,  # byte-identical duplicate of 11.01.07 PM (1)
    "WhatsApp Audio 2026-12-02 at 11.01.08 PM.aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.09 PM (1).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.09 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.10 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.11 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.12 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.14 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.16 PM (1).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.16 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.17 PM (1).aac": None,  # background cricket commentary noise
    "WhatsApp Audio 2026-12-02 at 11.01.17 PM.aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.18 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.19 PM (1).aac": ("grasp", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.19 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.20 PM (1).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.20 PM (2).aac": None,  # byte-identical duplicate of 11.01.20 PM (1)
    "WhatsApp Audio 2026-12-02 at 11.01.20 PM.aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.21 PM.aac": ("down", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.54 PM (1).aac": ("stop", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.54 PM (2).aac": ("up", 0),
    "WhatsApp Audio 2026-12-02 at 11.01.54 PM.aac": ("stop", 0),
}

_PS_MF_DECODER = r"""
param([string[]]$InPaths, [string[]]$OutPaths)
$code = @'
using System;
using System.IO;
using System.Runtime.InteropServices;

public class MfBatchDecoder {
    [DllImport("mfplat.dll", ExactSpelling = true)]
    public static extern int MFStartup(uint version, uint dwFlags);
    [DllImport("mfplat.dll", ExactSpelling = true)]
    public static extern int MFShutdown();
    [DllImport("mfplat.dll", ExactSpelling = true)]
    public static extern int MFCreateMediaType(out IntPtr ppMFType);
    [DllImport("mfreadwrite.dll", ExactSpelling = true)]
    public static extern int MFCreateSourceReaderFromURL([MarshalAs(UnmanagedType.LPWStr)] string pwszURL, IntPtr pAttributes, out IntPtr ppSourceReader);

    static readonly Guid MFMediaType_Audio = new Guid("73647561-0000-0010-8000-00AA00389B71");
    static readonly Guid MFAudioFormat_PCM = new Guid("00000001-0000-0010-8000-00AA00389B71");
    static readonly Guid MF_MT_MAJOR_TYPE = new Guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f");
    static readonly Guid MF_MT_SUBTYPE = new Guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5");
    static readonly Guid MF_MT_AUDIO_NUM_CHANNELS = new Guid("37e48bf5-645e-4c5b-89de-ada9e29b696a");
    static readonly Guid MF_MT_AUDIO_SAMPLES_PER_SECOND = new Guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba");
    static readonly Guid MF_MT_AUDIO_BITS_PER_SAMPLE = new Guid("f2deb57f-40fa-4764-aa33-ed4f2d1ff669");

    [ComImport, Guid("2cd2d921-c447-44a7-a13c-4adabfc247e3"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFAttributes {
        void _GetItem(); void _GetItemType(); void _CompareItem(); void _Compare();
        void _GetUINT32(); void _GetUINT64(); void _GetDouble(); void _GetGUID();
        void _GetStringLength(); void _GetString(); void _GetAllocatedString(); void _GetBlobSize();
        void _GetBlob(); void _GetAllocatedBlob(); void _GetUnknown(); void _SetItem();
        void _DeleteItem(); void _DeleteAllItems();
        int SetUINT32(ref Guid guidKey, uint unValue);
        void _SetUINT64(); void _SetDouble();
        int SetGUID(ref Guid guidKey, ref Guid guidValue);
    }

    [ComImport, Guid("70ae66f2-c809-4e4f-8915-bdcb406b7993"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFSourceReader {
        int GetStreamSelection(uint dwStreamIndex, out bool pfSelected);
        int SetStreamSelection(uint dwStreamIndex, bool fSelected);
        int GetNativeMediaType(uint dwStreamIndex, uint dwMediaTypeIndex, out IntPtr ppMediaType);
        int GetCurrentMediaType(uint dwStreamIndex, out IntPtr ppMediaType);
        int SetCurrentMediaType(uint dwStreamIndex, IntPtr pdwReserved, IntPtr pMediaType);
        int SetCurrentPosition(ref Guid guidTimeFormat, IntPtr varPosition);
        int ReadSample(uint dwStreamIndex, uint dwControlFlags, out uint pdwActualStreamIndex, out uint pdwStreamFlags, out long pllTimestamp, out IntPtr ppSample);
    }

    [ComImport, Guid("c40a00f2-b93a-4d80-ae8c-5a1c634f58e4"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFSample {
        void _GetItem(); void _GetItemType(); void _CompareItem(); void _Compare();
        void _GetUINT32(); void _GetUINT64(); void _GetDouble(); void _GetGUID();
        void _GetStringLength(); void _GetString(); void _GetAllocatedString(); void _GetBlobSize();
        void _GetBlob(); void _GetAllocatedBlob(); void _GetUnknown(); void _SetItem();
        void _DeleteItem(); void _DeleteAllItems(); void _SetUINT32(); void _SetUINT64(); void _SetDouble(); void _SetGUID();
        void _SetString(); void _SetBlob(); void _SetUnknown(); void _LockStore(); void _UnlockStore();
        void _GetCount(); void _GetItemByIndex(); void _CopyAllItems();
        int GetSampleFlags(out uint pdwSampleFlags);
        int SetSampleFlags(uint dwSampleFlags);
        int GetSampleTime(out long phnsSampleTime);
        int SetSampleTime(long hnsSampleTime);
        int GetSampleDuration(out long phnsSampleDuration);
        int SetSampleDuration(long hnsSampleDuration);
        int GetBufferCount(out uint pdwBufferCount);
        int GetBufferByIndex(uint dwIndex, out IntPtr ppBuffer);
        int ConvertToContiguousBuffer(out IntPtr ppBuffer);
    }

    [ComImport, Guid("045FA593-8799-42b8-BC8D-8968C6453507"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFMediaBuffer {
        int Lock(out IntPtr ppbBuffer, out uint pcbMaxLength, out uint pcbCurrentLength);
        int Unlock();
        int GetCurrentLength(out uint pcbCurrentLength);
    }

    public static void DecodeMany(string[] inPaths, string[] outPaths, uint sampleRate = 16000) {
        int hr = MFStartup(0x00020070, 0);
        if (hr < 0) Marshal.ThrowExceptionForHR(hr);
        try {
            for (int k = 0; k < inPaths.Length; k++) {
                if (File.Exists(outPaths[k]) && new FileInfo(outPaths[k]).Length > 1000) continue;
                IntPtr readerPtr = IntPtr.Zero;
                IntPtr typePtr = IntPtr.Zero;
                try {
                    hr = MFCreateSourceReaderFromURL(inPaths[k], IntPtr.Zero, out readerPtr);
                    if (hr < 0) continue;
                    var reader = (IMFSourceReader)Marshal.GetObjectForIUnknown(readerPtr);
                    hr = MFCreateMediaType(out typePtr);
                    var mt = (IMFAttributes)Marshal.GetObjectForIUnknown(typePtr);
                    Guid gMaj = MF_MT_MAJOR_TYPE, vMaj = MFMediaType_Audio;
                    Guid gSub = MF_MT_SUBTYPE, vSub = MFAudioFormat_PCM;
                    Guid gCh = MF_MT_AUDIO_NUM_CHANNELS, gSr = MF_MT_AUDIO_SAMPLES_PER_SECOND, gBits = MF_MT_AUDIO_BITS_PER_SAMPLE;
                    mt.SetGUID(ref gMaj, ref vMaj);
                    mt.SetGUID(ref gSub, ref vSub);
                    mt.SetUINT32(ref gCh, 1);
                    mt.SetUINT32(ref gSr, sampleRate);
                    mt.SetUINT32(ref gBits, 16);
                    hr = reader.SetCurrentMediaType(0xFFFFFFFD, IntPtr.Zero, typePtr);
                    if (hr < 0) continue;

                    using (var ms = new MemoryStream()) {
                        while (true) {
                            uint idx, flags; long ts; IntPtr samplePtr;
                            hr = reader.ReadSample(0xFFFFFFFD, 0, out idx, out flags, out ts, out samplePtr);
                            if (hr < 0 || (flags & 2) != 0) break;
                            if (samplePtr != IntPtr.Zero) {
                                var sample = (IMFSample)Marshal.GetObjectForIUnknown(samplePtr);
                                IntPtr bufPtr;
                                sample.ConvertToContiguousBuffer(out bufPtr);
                                var buf = (IMFMediaBuffer)Marshal.GetObjectForIUnknown(bufPtr);
                                IntPtr dataPtr; uint maxL, curL;
                                buf.Lock(out dataPtr, out maxL, out curL);
                                byte[] bytes = new byte[curL];
                                Marshal.Copy(dataPtr, bytes, 0, (int)curL);
                                buf.Unlock();
                                ms.Write(bytes, 0, (int)curL);
                                Marshal.Release(bufPtr);
                                Marshal.Release(samplePtr);
                            }
                        }
                        byte[] pcm = ms.ToArray();
                        using (var bw = new BinaryWriter(File.Open(outPaths[k], FileMode.Create))) {
                            bw.Write(System.Text.Encoding.ASCII.GetBytes("RIFF"));
                            bw.Write(36 + pcm.Length);
                            bw.Write(System.Text.Encoding.ASCII.GetBytes("WAVEfmt "));
                            bw.Write(16);
                            bw.Write((short)1);
                            bw.Write((short)1);
                            bw.Write((int)sampleRate);
                            bw.Write((int)(sampleRate * 2));
                            bw.Write((short)2);
                            bw.Write((short)16);
                            bw.Write(System.Text.Encoding.ASCII.GetBytes("data"));
                            bw.Write(pcm.Length);
                            bw.Write(pcm);
                        }
                    }
                } finally {
                    if (typePtr != IntPtr.Zero) Marshal.Release(typePtr);
                    if (readerPtr != IntPtr.Zero) Marshal.Release(readerPtr);
                }
            }
        } finally {
            MFShutdown();
        }
    }
}
'@
Add-Type -TypeDefinition $code
[MfBatchDecoder]::DecodeMany($InPaths, $OutPaths, 16000)
"""


def _decode_missing_with_mf(pairs: List[Tuple[Path, Path]]) -> None:
    if not pairs:
        return
    with tempfile.TemporaryDirectory(prefix="fyp_mf_decode_") as td:
        ps_path = Path(td) / "decode.ps1"
        ps_path.write_text(_PS_MF_DECODER, encoding="utf-8")
        in_arg = ",".join(str(src) for src, _ in pairs)
        out_arg = ",".join(str(dst) for _, dst in pairs)
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_path),
                "-InPaths",
                in_arg,
                "-OutPaths",
                out_arg,
            ],
            check=True,
        )


def segment_utterances(y: np.ndarray, sr: int = SR) -> List[Tuple[int, int]]:
    """Segment multi-utterance recording into isolated single-word `(start, end)` sample ranges."""
    y = y.astype(np.float32)
    if np.max(np.abs(y)) > 1.0:
        y = y / 32768.0
    y = y - float(np.mean(y))
    frame = int(sr * 0.020)  # 20 ms
    hop = int(sr * 0.010)    # 10 ms
    n_fr = max(1, (len(y) - frame) // hop + 1)
    rms = np.array([float(np.sqrt(np.mean(y[i * hop : i * hop + frame] ** 2) + 1e-12)) for i in range(n_fr)])
    floor = float(np.percentile(rms, 20))
    peak = float(np.percentile(rms, 98))
    thr = max(floor * 2.5, peak * 0.16, 0.008)
    active = rms > thr

    segs: List[Tuple[int, int]] = []
    in_s = False
    st = 0
    gap = 0
    for i, a in enumerate(active):
        if a:
            if not in_s:
                in_s = True
                st = i
            gap = 0
        elif in_s:
            gap += 1
            if gap >= 12:
                en = i - gap + 1
                if (en - st) >= 10:
                    segs.append((st * hop, min(len(y), en * hop + frame)))
                in_s = False
                gap = 0
    if in_s:
        en = n_fr - gap
        if (en - st) >= 10:
            segs.append((st * hop, min(len(y), en * hop + frame)))

    out: List[Tuple[int, int]] = []
    for a, b in segs:
        dur = (b - a) / float(sr)
        if dur <= 1.35:
            out.append((a, b))
        else:
            cur = a
            while (b - cur) / float(sr) > 1.35:
                lo = cur + int(0.45 * sr)
                hi = min(b - int(0.30 * sr), cur + int(1.15 * sr))
                if hi <= lo:
                    break
                f_lo, f_hi = lo // hop, min(n_fr - 1, hi // hop)
                cut_f = f_lo + int(np.argmin(rms[f_lo : f_hi + 1]))
                cut = cut_f * hop
                out.append((cur, cut))
                cur = cut
            if (b - cur) / float(sr) >= 0.12:
                out.append((cur, b))
    return out


def extract_1s_clip(y_float: np.ndarray, a: int, b: int, sr: int = SR) -> np.ndarray:
    """Extract segment `(a, b)` with +-100 ms context, centered/cropped to 1.0 s 16 kHz."""
    pad_ctx = int(0.10 * sr)
    s0 = max(0, a - pad_ctx)
    s1 = min(len(y_float), b + pad_ctx)
    seg = y_float[s0:s1].astype(np.float32)
    if len(seg) > TARGET_LEN:
        # Center on peak energy inside segment
        cs = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        starts = np.arange(0, len(seg) - TARGET_LEN + 1, sr // 40)
        best_s = int(starts[int(np.argmax(cs[starts + TARGET_LEN] - cs[starts]))])
        seg = seg[best_s : best_s + TARGET_LEN]
    elif len(seg) < TARGET_LEN:
        left = (TARGET_LEN - len(seg)) // 2
        seg = np.pad(seg, (left, TARGET_LEN - len(seg) - left))
    pk = float(np.max(np.abs(seg)))
    if pk > 0.98:
        seg = (seg * (0.95 / pk)).astype(np.float32)
    return seg


def _find_cached_wav(wav_cache: Optional[Path], aac_stem: str) -> Optional[Path]:
    if wav_cache is None or not wav_cache.is_dir():
        return None
    direct = wav_cache / f"{aac_stem}.wav"
    if direct.is_file():
        return direct
    matches = sorted(wav_cache.glob(f"*_{aac_stem}.wav"))
    if matches:
        return matches[0]
    return None


def _assign_recording_splits(items_by_label: Dict[str, List[str]]) -> Dict[str, str]:
    """Deterministic ~70/15/15 split at the source-recording level (strictly speaker-disjoint)."""
    rec_split: Dict[str, str] = {}
    for lbl, names in sorted(items_by_label.items()):
        n = len(names)
        if n >= 16:
            n_val, n_test = 2, 3
        elif n >= 15:
            n_val, n_test = 2, 3
        elif n >= 10:
            n_val, n_test = 2, 2
        else:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
        n_train = max(1, n - n_val - n_test)
        # Spread val/test evenly across sorted recording timestamps
        val_idxs = {int(round(i * (n - 1) / max(1, n_val))) for i in range(1, n_val + 1)}
        # Pick clean evenly spaced indices without overlap
        indices = list(range(n))
        rng = np.random.default_rng(42 + sum(ord(c) for c in lbl))
        perm = rng.permutation(indices).tolist()
        for rank, idx in enumerate(perm):
            if rank < n_train:
                sp = "train"
            elif rank < n_train + n_val:
                sp = "val"
            else:
                sp = "test"
            rec_split[names[idx]] = sp
        _ = val_idxs
    return rec_split


def prepare_custom_dataset(
    data_root: Path,
    wav_cache: Optional[Path] = None,
) -> Dict[str, object]:
    src_dir = data_root / "voice data"
    out_root = data_root / "custom_voice_segmented"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    aac_files = sorted(src_dir.glob("*.aac"))
    items_by_label: Dict[str, List[str]] = {}
    to_decode: List[Tuple[Path, Path]] = []
    wav_map: Dict[str, Path] = {}

    tmp_ctx = tempfile.TemporaryDirectory(prefix="fyp_custom_wav_")
    tmp_dir = Path(tmp_ctx.name)

    try:
        for p in aac_files:
            spec = VOICE_DATA_MANIFEST.get(p.name)
            if spec is None:
                continue
            lbl, _ = spec
            items_by_label.setdefault(lbl, []).append(p.name)
            cached = _find_cached_wav(wav_cache, p.stem)
            if cached is not None:
                wav_map[p.name] = cached
            else:
                dst = tmp_dir / f"{p.stem}.wav"
                wav_map[p.name] = dst
                to_decode.append((p, dst))

        if to_decode:
            _decode_missing_with_mf(to_decode)

        rec_split = _assign_recording_splits(items_by_label)
        splits_json: Dict[str, str] = {}
        counts_by_label: Dict[str, Dict[str, int]] = {}

        # Remove previously generated segmented wavs so rebuilds are clean
        if out_root.is_dir():
            for old_wav in out_root.rglob("*.wav"):
                old_wav.unlink()

        file_counter = 0
        for p in aac_files:
            spec = VOICE_DATA_MANIFEST.get(p.name)
            if spec is None:
                continue
            file_counter += 1
            lbl, drop_last = spec
            sp = rec_split[p.name]
            wav_p = wav_map[p.name]
            sr, y = wavfile.read(str(wav_p))
            y_arr = np.asarray(y)
            if y_arr.dtype.kind == "i":
                y_f = y_arr.astype(np.float32) / float(np.iinfo(y_arr.dtype).max)
            else:
                y_f = y_arr.astype(np.float32)
            if y_f.ndim > 1:
                y_f = y_f.mean(axis=1)

            segs = segment_utterances(y_f, sr=sr)
            if drop_last > 0 and len(segs) > drop_last:
                segs = segs[:-drop_last]

            lbl_dir = out_root / lbl
            lbl_dir.mkdir(parents=True, exist_ok=True)
            counts_by_label.setdefault(lbl, {"train": 0, "val": 0, "test": 0, "files": 0})
            counts_by_label[lbl]["files"] += 1

            for ui, (a, b) in enumerate(segs):
                clip_f = extract_1s_clip(y_f, a, b, sr=sr)
                pcm16 = np.clip(np.round(clip_f * 32767.0), -32768, 32767).astype(np.int16)
                fname = f"nust{file_counter:02d}_nohash_{ui:02d}.wav"
                out_wav = lbl_dir / fname
                wavfile.write(str(out_wav), SR, pcm16)
                rel_key = f"custom_voice_segmented/{lbl}/{fname}"
                splits_json[rel_key] = sp
                counts_by_label[lbl][sp] += 1

        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "splits.json").write_text(json.dumps(splits_json, indent=2, sort_keys=True), encoding="utf-8")
        return {
            "out_root": str(out_root),
            "total_utterances": len(splits_json),
            "counts": counts_by_label,
        }
    finally:
        tmp_ctx.cleanup()


def main() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Segment custom AAC voice recordings into 1s WAV clips.")
    parser.add_argument("--data-root", type=Path, default=root_dir / "Voice Signals Data Set")
    parser.add_argument("--wav-cache", type=Path, default=None, help="Optional pre-decoded 16kHz WAV folder")
    args = parser.parse_args()

    info = prepare_custom_dataset(args.data_root, wav_cache=args.wav_cache)
    print(f"Segmented custom voice dataset -> {info['out_root']} ({info['total_utterances']} utterances)")
    for lbl, c in sorted(info["counts"].items()):
        tot = c["train"] + c["val"] + c["test"]
        print(f"  {lbl:<8}: files={c['files']:2d} | total={tot:3d} (train={c['train']}, val={c['val']}, test={c['test']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
