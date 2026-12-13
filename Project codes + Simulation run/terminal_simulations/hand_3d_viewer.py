"""
3D Articulated Prosthetic Hand Glove Engine & Live Companion Viewer.

Provides two synchronized zero-dependency-extra 3D visualizations grounded in
the physical materialization of the FYP BCI/Voice prosthetic glove:
  1. `render_3d_terminal_hand(...)`: Fast 3D lit-mesh projection rasterized to
     24-bit RGB Unicode half-blocks (or shaded ASCII relief under `--ascii`)
     directly inside the Windows Command Prompt dashboard (no stick lines).
  2. `Hand3DBridge` + `TkHand3DViewer`: Non-blocking Tkinter 3D interactive
     companion window (drag to orbit 360 deg, scroll to zoom, view presets)
     showing the CF-PETG dorsal exoskeleton, breathable nylon/TPU glove liner,
     Shore-30A silicone grip pads, 3-phalanx articulated digits, opposable 2-DOF
     thumb, dynamic braided Dyneema tendons, and live Arduino Uno servo pins.

Standalone demo usage:
  python terminal_simulations\\hand_3d_viewer.py --demo
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rich.color import Color
from rich.style import Style
from rich.text import Text

# Packed material category IDs for vectorized PBR shading
CAT_OTHER = 0
CAT_PHALANX = 1
CAT_KNUCKLE = 2
CAT_COPPER = 3
CAT_SCREEN = 4
CAT_PAD = 5
CAT_GLOW = 6

CAT_NAME_TO_ID: Dict[str, int] = {
    "cuff": CAT_OTHER,
    "liner": CAT_OTHER,
    "exo": CAT_OTHER,
    "phalanx": CAT_PHALANX,
    "knuckle": CAT_KNUCKLE,
    "copper": CAT_COPPER,
    "screen": CAT_SCREEN,
    "pad": CAT_PAD,
    "glow": CAT_GLOW,
}


def _faces_to_arrays(faces: List["Hand3DFace"]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of `Hand3DFace` objects into contiguous NumPy `(verts, rgb, cat)` arrays."""
    if not faces:
        return (
            np.empty((0, 4, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.int8),
        )
    verts = np.stack([f.verts for f in faces], axis=0).astype(np.float32)
    rgb = np.array([f.rgb for f in faces], dtype=np.float32)
    cat = np.array([CAT_NAME_TO_ID.get(f.category, CAT_OTHER) for f in faces], dtype=np.int8)
    return verts, rgb, cat

# ---------------------------------------------------------------------------
# Physical Glove Material Specification (used in UI & THESIS documentation)
# ---------------------------------------------------------------------------

GLOVE_MATERIAL_SPEC = {
    "substrate": "Breathable Nylon/Spandex compression glove liner",
    "exoskeleton": "3D-printed Carbon-Fiber PETG dorsal shield & phalanx rings",
    "tendons": "0.7 mm Braided UHMWPE (Dyneema) palmar flexor tendons in PTFE sleeves",
    "return_band": "Dorsal elastic silicone-nylon extension return bands",
    "grip_pads": "Molded Shore-30A Silicone / TPU-95A palmar & fingertip friction pads",
    "actuators": "5x Servo actuators (D3 Thumb, D5 Index, D6 Middle, D9 Ring, D10 Pinky) @ 5-6V >=3A BEC",
}


@dataclass
class Hand3DFace:
    verts: np.ndarray          # (4, 3) float32 quad vertices in world coordinates
    rgb: Tuple[int, int, int]  # Base material RGB
    category: str              # "cuff", "liner", "exo", "phalanx", "pad", "knuckle", "copper", "screen", "glow"


# ---------------------------------------------------------------------------
# Curated Material Style Presets & Gesture Kinematics
# ---------------------------------------------------------------------------

STYLE_NAMES: Tuple[str, ...] = ("Mecha Ceramic", "Cyber Holo", "Biomech Gold", "Stealth Carbon")

STYLE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Mecha Ceramic": {
        "cuff": (34, 40, 52),
        "liner": (24, 29, 39),
        "exo": (46, 54, 68),
        "phalanx": (222, 230, 242),
        "knuckle": (232, 238, 248),
        "copper": (226, 102, 48),
        "screen": (42, 54, 78),
        "palm_pad": (32, 38, 50),
        "tendon_idle": (96, 186, 238),
        "tendon_active": (56, 224, 255),
        "bg_rgb": (30, 36, 49),
        "bg_hex": "#1e2431",
        "spec_boost": 0.90,
        "armor_ambient": 0.44,
    },
    "Cyber Holo": {
        "cuff": (36, 48, 70),
        "liner": (54, 70, 96),
        "exo": (24, 34, 54),
        "phalanx": (168, 188, 214),
        "knuckle": (122, 144, 174),
        "copper": (218, 124, 54),
        "screen": (22, 48, 76),
        "palm_pad": (26, 126, 148),
        "tendon_idle": (132, 186, 232),
        "tendon_active": (251, 191, 36),
        "bg_rgb": (7, 12, 23),
        "bg_hex": "#070c17",
        "spec_boost": 1.05,
        "armor_ambient": 0.28,
    },
    "Biomech Gold": {
        "cuff": (26, 30, 42),
        "liner": (44, 50, 66),
        "exo": (20, 23, 32),
        "phalanx": (204, 194, 172),
        "knuckle": (196, 158, 74),
        "copper": (232, 118, 42),
        "screen": (28, 34, 48),
        "palm_pad": (156, 114, 42),
        "tendon_idle": (204, 176, 112),
        "tendon_active": (253, 224, 71),
        "bg_rgb": (10, 10, 18),
        "bg_hex": "#0a0a12",
        "spec_boost": 1.25,
        "armor_ambient": 0.30,
    },
    "Stealth Carbon": {
        "cuff": (22, 26, 34),
        "liner": (38, 46, 58),
        "exo": (16, 20, 28),
        "phalanx": (126, 138, 156),
        "knuckle": (92, 106, 126),
        "copper": (212, 92, 48),
        "screen": (24, 34, 50),
        "palm_pad": (34, 88, 122),
        "tendon_idle": (148, 163, 184),
        "tendon_active": (56, 189, 248),
        "bg_rgb": (6, 9, 16),
        "bg_hex": "#060910",
        "spec_boost": 0.90,
        "armor_ambient": 0.26,
    },
}


def _clamp_rgb(rgb: Sequence[float]) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(round(rgb[0])))),
        max(0, min(255, int(round(rgb[1])))),
        max(0, min(255, int(round(rgb[2])))),
    )


def _blend_rgb(c0: Sequence[float], c1: Sequence[float], t: float) -> Tuple[int, int, int]:
    t_c = max(0.0, min(1.0, float(t)))
    return _clamp_rgb(
        (
            c0[0] + (c1[0] - c0[0]) * t_c,
            c0[1] + (c1[1] - c0[1]) * t_c,
            c0[2] + (c1[2] - c0[2]) * t_c,
        )
    )


def _rgb_to_hex(rgb: Sequence[int]) -> str:
    r, g, b = _clamp_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _resolve_state_accent(state_label: str, style_name: str = "Mecha Ceramic") -> Tuple[int, int, int]:
    st = state_label.upper()
    if "HALT" in st or "STOP" in st:
        return (244, 63, 78)
    if "HOLD" in st or "ARTIFACT" in st:
        return (245, 162, 24)
    if any(k in st for k in ("GRASP", "PALMAR", "LATERAL", "CYLINDRICAL", "LUMBRICAL", "SPHER", "TRIPOD", "GLASS", "SPOON", "BALL", "BOTTLE", "CUBE", "CARD", "CUP", "RIGHT", "PINCH", "UP", "LEFT", "DOWN", "HOOK")):
        if style_name == "Biomech Gold":
            return (251, 191, 36)
        if style_name == "Mecha Ceramic":
            return (56, 208, 255)
        if style_name == "Stealth Carbon":
            return (56, 189, 248)
        return (34, 211, 238)
    if any(k in st for k in ("OPEN", "RELEASE", "EXTENSION", "GO", "RUN")):
        return (48, 224, 190) if style_name == "Mecha Ceramic" else (52, 211, 153)
    if style_name == "Biomech Gold":
        return (234, 179, 8)
    if style_name == "Mecha Ceramic":
        return (64, 196, 255)
    if style_name == "Stealth Carbon":
        return (94, 165, 230)
    return (56, 189, 248)


# (pitch_deg, roll_deg, yaw_deg, bob_amp, bob_freq, energy_level, y_lift)
_GESTURE_POSE_TABLE: Tuple[Tuple[Tuple[str, ...], Tuple[float, float, float, float, float, float, float]], ...] = (
    (("HALT", "STOP"), (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
    (("HOLD", "ARTIFACT"), (4.0, -4.0, -3.0, 0.8, 2.2, 0.55, 0.0)),
    (("LUMBRICAL", "CARD"), (-2.0, -6.0, -5.0, 1.2, 2.2, 0.96, 1.5)),
    (("LATERAL", "SPOON", "PINCH", "TRIPOD", "CUBE"), (6.0, -10.0, -8.0, 1.4, 2.2, 0.95, 2.0)),
    (("UP",), (-20.0, 0.0, 0.0, 2.0, 2.4, 0.98, 14.0)),
    (("DOWN",), (28.0, 0.0, 0.0, 1.8, 2.4, 0.92, -12.0)),
    (("CYLINDRICAL", "PALMAR", "GLASS", "BOTTLE", "CUP", "SPHER", "BALL", "GRASP"), (-5.0, 5.0, 4.0, 1.1, 2.2, 1.0, 0.0)),
    (("LEFT", "HOOK"), (2.0, 18.0, -20.0, 1.4, 2.2, 0.92, 0.0)),
    (("RIGHT",), (2.0, -18.0, 20.0, 1.4, 2.2, 0.92, 0.0)),
    (("OPEN", "RELEASE", "EXTENSION", "GO", "RUN"), (-4.0, 0.0, 0.0, 1.6, 2.0, 0.78, 2.0)),
)


def compute_gesture_pose(
    state_label: str,
    t_anim: float,
    estop: bool = False,
) -> Tuple[Tuple[float, float, float, float], float, float]:
    """
    Compute dynamic wrist pose `(pitch_deg, roll_deg, yaw_deg, hover_y)`,
    glow pulse phase `[0..1]`, and energy level `[0..1]` for the current state.
    """
    st = state_label.upper()
    base = (2.0, 0.0, 0.0, 2.4, 1.85, 0.30, 0.0)
    if estop:
        base = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    else:
        for tokens, cfg in _GESTURE_POSE_TABLE:
            if any(tok in st for tok in tokens):
                base = cfg
                break

    pitch, roll, yaw, amp, freq, energy, y_lift = base
    locked = estop or ("HALT" in st) or ("STOP" in st)
    pulse = 0.5 + 0.5 * math.sin(t_anim * (7.2 if locked else (4.6 if energy > 0.6 else 3.0)))
    if locked:
        return (pitch, roll, yaw, y_lift), pulse, energy

    hover_y = y_lift + amp * math.sin(t_anim * freq)
    roll += 2.6 * math.sin(t_anim * 1.15)
    pitch += 2.0 * math.cos(t_anim * 1.45)
    yaw += 2.2 * math.sin(t_anim * 0.85)
    return (pitch, roll, yaw, hover_y), pulse, energy


# ---------------------------------------------------------------------------
# 3D Forward Kinematics & Articulated Prosthetic Mesh Builder
# ---------------------------------------------------------------------------

class ProstheticHand3DModel:
    """
    Parametric 3D right-hand bionic prosthetic forward-kinematics mesh generator.
    Servo order: [Thumb(D3), Index(D5), Middle(D6), Ring(D9), Pinky(D10)] in 0..180 deg.
    Coordinate system (anatomical right hand):
      +X : radial (Thumb side, +X) <- center -> ulnar (Pinky side, -X)
      +Y : proximal forearm/wrist (-Y) -> distal fingertips (+Y)
      +Z : dorsal carapace/back (-Z) -> palmar flexor side (+Z)
    """

    def __init__(self) -> None:
        # Dramatic upper-dorsal studio key light + cool fill/rim for ceramic armor contrast
        self.key_light = self._unit(np.array([-0.38, 0.55, -0.74], dtype=np.float32))
        self.rim_light = self._unit(np.array([0.62, 0.28, 0.73], dtype=np.float32))
        self.half_light = self._unit(self.key_light + np.array([0.0, 0.0, 1.0], dtype=np.float32))
        self.half_cam = self._unit(np.array([-0.28, 0.44, 0.85], dtype=np.float32))
        self._static_cache: Dict[Tuple[str, str], Tuple[np.ndarray, ...]] = {}
        self._finger_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[np.ndarray, float]]]] = {}
        self._obj_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @staticmethod
    def compute_camera_matrix(azim_deg: float, elev_deg: float, roll_deg: float = 0.0) -> np.ndarray:
        """Return 3x3 view rotation matrix from azimuth, elevation, and optional screen roll."""
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        rl = math.radians(roll_deg)
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        cr, sr = math.cos(rl), math.sin(rl)
        ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float32)
        rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return rz @ rx @ ry

    @staticmethod
    def compute_wrist_matrix(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
        """Return 3x3 wrist gimbal rotation matrix (X=pitch, Z=roll, Y=yaw)."""
        px, rz, yy = math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)
        cp, sp = math.cos(px), math.sin(px)
        cr, sr = math.cos(rz), math.sin(rz)
        cy, sy = math.cos(yy), math.sin(yy)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        rz_m = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        return ry @ rz_m @ rx

    @staticmethod
    def project_points(
        pts3d: np.ndarray,
        rot: np.ndarray,
        cam_dist: float,
        cx: float,
        cy: float,
        scale: float,
        y_shift: float = 4.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project `(N, 3)` world points (centered around `y_shift`) to 2D coords and depth."""
        pts_c = np.asarray(pts3d, dtype=np.float32).copy()
        pts_c[:, 1] -= y_shift
        vr = pts_c @ rot.T
        persp = cam_dist / np.maximum(65.0, cam_dist - vr[:, 2])
        sx = cx + vr[:, 0] * scale * persp
        sy = cy - vr[:, 1] * scale * persp
        return np.stack([sx, sy], axis=1), vr[:, 2]

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-7 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    @staticmethod
    def _rot_axis(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
        """Rodrigues rotation of vector/points `v` around unit `axis`."""
        c = math.cos(angle_rad)
        s = math.sin(angle_rad)
        if v.ndim == 1:
            vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
            kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
            k_dot_v = (kx * vx + ky * vy + kz * vz) * (1.0 - c)
            cx = ky * vz - kz * vy
            cy = kz * vx - kx * vz
            cz = kx * vy - ky * vx
            return np.array(
                [vx * c + cx * s + kx * k_dot_v, vy * c + cy * s + ky * k_dot_v, vz * c + cz * s + kz * k_dot_v],
                dtype=np.float32,
            )
        dots = np.sum(v * axis[None, :], axis=1, keepdims=True)
        return v * c + np.cross(np.broadcast_to(axis, v.shape), v) * s + axis[None, :] * dots * (1.0 - c)

    @staticmethod
    def _orient_quad(quad: np.ndarray, interior: np.ndarray) -> np.ndarray:
        """Guarantee outward counter-clockwise winding relative to `interior`."""
        q0, q1, q2, q3 = quad[0], quad[1], quad[2], quad[3]
        ax, ay, az = float(q1[0] - q0[0]), float(q1[1] - q0[1]), float(q1[2] - q0[2])
        bx, by, bz = float(q2[0] - q0[0]), float(q2[1] - q0[1]), float(q2[2] - q0[2])
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        cx = 0.25 * (float(q0[0]) + float(q1[0]) + float(q2[0]) + float(q3[0])) - float(interior[0])
        cy = 0.25 * (float(q0[1]) + float(q1[1]) + float(q2[1]) + float(q3[1])) - float(interior[1])
        cz = 0.25 * (float(q0[2]) + float(q1[2]) + float(q2[2]) + float(q3[2])) - float(interior[2])
        if nx * cx + ny * cy + nz * cz < 0.0:
            return quad[[0, 3, 2, 1]]
        return quad

    _BOX_QUADS = np.array(
        [[3, 2, 6, 7], [1, 0, 4, 5], [0, 3, 7, 4], [2, 1, 5, 6], [4, 7, 6, 5], [0, 1, 2, 3]],
        dtype=np.intp,
    )
    _PRISM_TRIG: Dict[int, Tuple[Tuple[float, float], ...]] = {
        n: tuple((math.cos(i * (2.0 * math.pi / n)), math.sin(i * (2.0 * math.pi / n))) for i in range(n))
        for n in (4, 6, 8, 10)
    }
    _PRISM_TRIG_ARR: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        n: (
            np.array([c for c, _ in pts], dtype=np.float32),
            np.array([s for _, s in pts], dtype=np.float32),
        )
        for n, pts in _PRISM_TRIG.items()
    }

    @staticmethod
    def _batch_orient_quads(quads: np.ndarray, interior: np.ndarray) -> np.ndarray:
        """Vectorized outward CCW winding check for `(Q, 4, 3)` quads relative to `interior`."""
        e1 = quads[:, 1, :] - quads[:, 0, :]
        e2 = quads[:, 2, :] - quads[:, 0, :]
        normals = np.cross(e1, e2)
        centers = quads.mean(axis=1) - interior[None, :]
        flip = np.sum(normals * centers, axis=1) < 0.0
        if np.any(flip):
            quads = quads.copy()
            quads[flip] = quads[flip][:, [0, 3, 2, 1], :]
        return quads

    @classmethod
    def _box_faces(
        cls,
        center: Tuple[float, float, float],
        half_ext: Tuple[float, float, float],
        rgb: Tuple[int, int, int],
        category: str,
        taper_top: float = 1.0,
    ) -> List[Hand3DFace]:
        cx, cy, cz = center
        hx, hy, hz = half_ext
        tx, tz = hx * taper_top, hz * taper_top
        v = np.array(
            [
                [cx - hx, cy - hy, cz - hz],  # 0 BBL
                [cx + hx, cy - hy, cz - hz],  # 1 BBR
                [cx + hx, cy - hy, cz + hz],  # 2 BFR
                [cx - hx, cy - hy, cz + hz],  # 3 BFL
                [cx - tx, cy + hy, cz - tz],  # 4 TBL
                [cx + tx, cy + hy, cz - tz],  # 5 TBR
                [cx + tx, cy + hy, cz + tz],  # 6 TFR
                [cx - tx, cy + hy, cz + tz],  # 7 TFL
            ],
            dtype=np.float32,
        )
        quads = v[cls._BOX_QUADS]
        return [
            Hand3DFace(quads[0], rgb, category),
            Hand3DFace(quads[1], rgb, category),
            Hand3DFace(quads[2], rgb, category),
            Hand3DFace(quads[3], rgb, category),
            Hand3DFace(quads[4], rgb, category),
            Hand3DFace(quads[5], rgb, category),
        ]

    @classmethod
    def _octa_plate_faces(
        cls,
        center: Tuple[float, float, float],
        half_ext: Tuple[float, float, float],
        rgb: Tuple[int, int, int],
        category: str,
        chamfer: float = 0.24,
        taper_back: float = 0.80,
        taper_front: float = 1.0,
    ) -> List[Hand3DFace]:
        """Build a 10-to-14-face chamfered octagonal bionic armor plate oriented along Z."""
        cx, cy, cz = center
        hx, hy, hz = half_ext
        ox = 1.0 - chamfer

        def _ring(z_val: float, scale_xy: float) -> List[np.ndarray]:
            sx, sy = hx * scale_xy, hy * scale_xy
            coords = [
                (-sx * ox, sy),
                (sx * ox, sy),
                (sx, sy * ox),
                (sx, -sy * ox),
                (sx * ox, -sy),
                (-sx * ox, -sy),
                (-sx, -sy * ox),
                (-sx, sy * ox),
            ]
            return [np.array([cx + dx, cy + dy, z_val], dtype=np.float32) for dx, dy in coords]

        r_neg = _ring(cz - hz, taper_back)
        r_pos = _ring(cz + hz, taper_front)
        ic = np.array([cx, cy, cz], dtype=np.float32)
        faces: List[Hand3DFace] = []

        # Dorsal (-Z) and Palmar (+Z) octagonal caps decomposed into 3 clean convex quads each
        for cap_pts in (r_neg, r_pos):
            faces.append(Hand3DFace(cls._orient_quad(np.stack([cap_pts[0], cap_pts[1], cap_pts[2], cap_pts[7]], 0), ic), rgb, category))
            faces.append(Hand3DFace(cls._orient_quad(np.stack([cap_pts[7], cap_pts[2], cap_pts[3], cap_pts[6]], 0), ic), rgb, category))
            faces.append(Hand3DFace(cls._orient_quad(np.stack([cap_pts[6], cap_pts[3], cap_pts[4], cap_pts[5]], 0), ic), rgb, category))

        # 8 perimeter sloped bevel walls
        for i in range(8):
            j = (i + 1) % 8
            q = np.stack([r_neg[i], r_neg[j], r_pos[j], r_pos[i]], axis=0).astype(np.float32)
            faces.append(Hand3DFace(cls._orient_quad(q, ic), rgb, category))
        return faces

    @classmethod
    def _prism_along_axis(
        cls,
        p0: np.ndarray,
        p1: np.ndarray,
        p_norm: np.ndarray,
        lat_axis: np.ndarray,
        r0: float,
        r1: float,
        rgb: Tuple[int, int, int],
        category: str,
        n_sides: int = 4,
        oval_z: float = 0.85,
        add_caps: bool = False,
        add_base_cap: bool = False,
    ) -> List[Hand3DFace]:
        """Build a closed N-sided mechanical prism along `p0 -> p1` using vectorized rings."""
        trig_arr = cls._PRISM_TRIG_ARR.get(n_sides)
        if trig_arr is None:
            ang = np.arange(n_sides, dtype=np.float32) * ((2.0 * math.pi) / n_sides)
            trig_arr = (np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32))
        ca, sa = trig_arr
        offsets = lat_axis[None, :] * ca[:, None] + p_norm[None, :] * (oval_z * sa[:, None])
        ring0 = p0[None, :] + offsets * float(r0)
        ring1 = p1[None, :] + offsets * float(r1)
        ic = 0.5 * (p0 + p1)

        idx = np.arange(n_sides)
        nxt = (idx + 1) % n_sides
        side_quads = np.stack([ring0[idx], ring0[nxt], ring1[nxt], ring1[idx]], axis=1).astype(np.float32)
        side_quads = cls._batch_orient_quads(side_quads, ic)
        faces: List[Hand3DFace] = [Hand3DFace(side_quads[i], rgb, category) for i in range(n_sides)]

        cap_rings = []
        if add_caps:
            cap_rings.append(ring1)
        if add_base_cap:
            cap_rings.append(ring0)
        for cap_r in cap_rings:
            if n_sides == 4:
                faces.append(Hand3DFace(cls._orient_quad(cap_r.astype(np.float32), ic), rgb, category))
            elif n_sides >= 6:
                cap_list = []
                for k_c in range(1, n_sides - 1, 2):
                    k1 = k_c
                    k2 = min(n_sides - 1, k_c + 1)
                    k3 = min(n_sides - 1, k_c + 2)
                    cap_list.append(cap_r[[0, k1, k2, k3]])
                if cap_list:
                    cq = cls._batch_orient_quads(np.stack(cap_list, axis=0).astype(np.float32), ic)
                    for k_q in range(len(cq)):
                        faces.append(Hand3DFace(cq[k_q], rgb, category))
        return faces

    @classmethod
    def _bionic_segment_faces(
        cls,
        p0: np.ndarray,
        p1: np.ndarray,
        t_dir: np.ndarray,
        p_norm: np.ndarray,
        lat_axis: np.ndarray,
        r0: float,
        r1: float,
        armor_rgb: Tuple[int, int, int],
        core_rgb: Tuple[int, int, int],
        exo_rgb: Tuple[int, int, int],
        copper_rgb: Tuple[int, int, int],
        pad_rgb: Tuple[int, int, int],
        glow_col: Tuple[int, int, int],
        is_distal: bool = False,
        led_side: int = 0,
        detail: str = "high",
    ) -> List[Hand3DFace]:
        """
        Build a layered robotic finger phalanx matching the reference CAD stack:
          - Recessed dark mechanical core + optional ribbed PIP/DIP flex bellows
          - Sculpted ceramic-white dorsal armor fairing shell wrapping `-p_norm`
          - Dark grooved palmar grip pad (`+p_norm`)
          - Exposed copper micro-servo hinge pin (`detail == 'high'`)
          - Glowing cyan side light-blade on Index/Thumb + dorsal indicator dot
        """
        faces: List[Hand3DFace] = []
        if detail == "low":
            # Lean high-speed terminal silhouette preserving ceramic armor + Index/Thumb cyan blade
            faces.extend(
                cls._prism_along_axis(
                    p0, p1, p_norm, lat_axis, r0 * 0.98, r1 * 0.94, armor_rgb, "phalanx", n_sides=4, oval_z=0.86, add_caps=is_distal
                )
            )
            if led_side != 0 and not is_distal:
                b0 = p0 + (p1 - p0) * 0.18 + lat_axis * (led_side * r0 * 0.88) - p_norm * (r0 * 0.52)
                b1 = p0 + (p1 - p0) * 0.80 + lat_axis * (led_side * r1 * 0.88) - p_norm * (r1 * 0.52)
                faces.extend(
                    cls._prism_along_axis(b0, b1, p_norm, lat_axis, 0.95, 0.85, glow_col, "glow", n_sides=4)
                )
            return faces

        # 1. Inner dark mechanical chassis core
        faces.extend(
            cls._prism_along_axis(
                p0, p1, p_norm, lat_axis, r0 * 0.74, r1 * 0.74, core_rgb, "liner", n_sides=6, oval_z=0.82, add_caps=is_distal
            )
        )

        # 2. Ribbed flex bellows near proximal joint gap (high detail)
        seg_v = p1 - p0
        for rb_i in range(2):
            f0 = 0.04 + rb_i * 0.09
            f1 = f0 + 0.055
            faces.extend(
                cls._prism_along_axis(
                    p0 + seg_v * f0,
                    p0 + seg_v * f1,
                    p_norm,
                    lat_axis,
                    r0 * 0.90,
                    r0 * 0.88,
                    exo_rgb if rb_i == 0 else core_rgb,
                    "cuff",
                    n_sides=4,
                    oval_z=0.88,
                )
            )

        # 3. Sculpted outer ceramic-white dorsal armor hood wrapping `-p_norm` (-64..+64 deg)
        a_s = p0 + (p1 - p0) * 0.14
        a_e = p1 - (p1 - p0) * (0.04 if is_distal else 0.12)
        ar0 = r0 * 1.07
        ar1 = r1 * (0.94 if is_distal else 1.06)
        hood_angles = (-1.12, -0.46, 0.46, 1.12)  # measured from dorsal -p_norm toward ±lat_axis
        out0 = [a_s + (-p_norm * math.cos(a) * 0.92 + lat_axis * math.sin(a)) * ar0 for a in hood_angles]
        out1 = [a_e + (-p_norm * math.cos(a) * 0.92 + lat_axis * math.sin(a)) * ar1 for a in hood_angles]
        in0 = [a_s + (-p_norm * math.cos(a) * 0.74 + lat_axis * math.sin(a)) * (ar0 * 0.78) for a in hood_angles]
        in1 = [a_e + (-p_norm * math.cos(a) * 0.74 + lat_axis * math.sin(a)) * (ar1 * 0.78) for a in hood_angles]
        ic_shell = 0.5 * (a_s + a_e) - p_norm * (0.25 * r0)

        for k in range(3):
            faces.append(
                Hand3DFace(
                    cls._orient_quad(np.stack([out0[k], out0[k + 1], out1[k + 1], out1[k]], 0).astype(np.float32), ic_shell),
                    armor_rgb,
                    "phalanx",
                )
            )
        # Stepped lateral bevel skirts + distal armor lip
        faces.append(
            Hand3DFace(cls._orient_quad(np.stack([in0[0], out0[0], out1[0], in1[0]], 0).astype(np.float32), ic_shell), exo_rgb, "exo")
        )
        faces.append(
            Hand3DFace(cls._orient_quad(np.stack([out0[3], in0[3], in1[3], out1[3]], 0).astype(np.float32), ic_shell), exo_rgb, "exo")
        )
        for k in range(3):
            faces.append(
                Hand3DFace(cls._orient_quad(np.stack([out1[k], out1[k + 1], in1[k + 1], in1[k]], 0).astype(np.float32), ic_shell), armor_rgb, "phalanx")
            )

        # 4. Dark grooved palmar grip bumper (`+p_norm`)
        g0 = p0 + (p1 - p0) * 0.22 + p_norm * (r0 * 0.42)
        g1 = p1 - (p1 - p0) * 0.08 + p_norm * (r1 * 0.42)
        faces.extend(
            cls._prism_along_axis(
                g0, g1, p_norm, lat_axis, r0 * 0.60, r1 * 0.54, pad_rgb, "pad" if is_distal else "exo", n_sides=4, oval_z=0.68, add_caps=is_distal
            )
        )

        # 5. Exposed copper-orange micro-servo pin inside lateral open cavity
        if not is_distal:
            side_sign = float(led_side) if led_side != 0 else 1.0
            pin_c0 = p0 + (p1 - p0) * 0.36 + lat_axis * (side_sign * r0 * 0.72) + p_norm * (r0 * 0.16)
            pin_c1 = p0 + (p1 - p0) * 0.62 + lat_axis * (side_sign * r0 * 0.72) + p_norm * (r0 * 0.16)
            faces.extend(
                cls._prism_along_axis(pin_c0, pin_c1, p_norm, lat_axis, r0 * 0.26, r0 * 0.26, copper_rgb, "copper", n_sides=4, add_caps=True)
            )

        # 6. Luminous cyan side light-blade (Index/Thumb) + dorsal micro-LED dot
        if led_side != 0 and not is_distal:
            b0 = p0 + (p1 - p0) * 0.18 + lat_axis * (led_side * r0 * 0.88) - p_norm * (r0 * 0.56)
            b1 = p0 + (p1 - p0) * 0.80 + lat_axis * (led_side * r1 * 0.88) - p_norm * (r1 * 0.56)
            faces.extend(
                cls._prism_along_axis(b0, b1, p_norm, lat_axis, 0.95, 0.85, glow_col, "glow", n_sides=4, add_caps=True)
            )
        elif not is_distal:
            dot0 = p0 + (p1 - p0) * 0.74 - p_norm * (r1 * 1.00)
            dot1 = p0 + (p1 - p0) * 0.88 - p_norm * (r1 * 1.00)
            faces.extend(
                cls._prism_along_axis(dot0, dot1, p_norm, lat_axis, r1 * 0.20, r1 * 0.18, glow_col, "glow", n_sides=4)
            )

        return faces

    @classmethod
    def _build_target_object_faces(
        cls,
        target_object: str,
        object_contact: bool,
        accent: Tuple[int, int, int],
        pulse_phase: float,
        grip_progress: float = 1.0,
        t_anim: float = 0.0,
    ) -> List[Hand3DFace]:
        """
        Build optional 3D target object geometry for Stage 1 BNCI2020-001 (nm000178)
        + BCI IV 2a/2b reach-and-grasp & object sensory visualization
        ('GLASS', 'SPOON', 'BALL', 'BOTTLE', 'CUBE').
        """
        obj = (target_object or "NONE").upper()
        if obj in ("NONE", "", "IDLE"):
            return []

        faces: List[Hand3DFace] = []
        y_ax = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        x_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        gp = max(0.0, min(1.0, float(grip_progress)))
        if object_contact:
            reach_off = np.zeros(3, dtype=np.float32)
        else:
            reach_off = np.array(
                [
                    1.2 * (1.0 - gp),
                    5.5 * (1.0 - gp) + 1.4 * math.sin(t_anim * 2.6),
                    10.5 * (1.0 - gp),
                ],
                dtype=np.float32,
            )

        if "BOTTLE" in obj or "FLASK" in obj:
            # Tall hydro water bottle with base, body, optical label belt, tapered shoulder, neck & cap
            body_col = _blend_rgb((48, 175, 225), accent, 0.28 + 0.18 * pulse_phase) if object_contact else (42, 120, 164)
            base_col = (34, 58, 98)
            band_col = _blend_rgb((72, 248, 196), accent, 0.35 + 0.25 * pulse_phase) if object_contact else (105, 165, 200)
            cap_col = (234, 244, 255) if object_contact else (180, 198, 220)
            cx_o, cz_o = 1.5 + float(reach_off[0]), 22.5 + float(reach_off[2])
            y0_o = float(reach_off[1])
            faces.extend(cls._prism_along_axis(np.array([cx_o, 4.0 + y0_o, cz_o], np.float32), np.array([cx_o, 9.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 10.8, 12.2, base_col, "exo", n_sides=10, oval_z=1.0, add_base_cap=True))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 9.5 + y0_o, cz_o], np.float32), np.array([cx_o, 32.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 12.2, 12.2, body_col, "screen", n_sides=10, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 19.5 + y0_o, cz_o], np.float32), np.array([cx_o, 24.0 + y0_o, cz_o], np.float32), z_ax, x_ax, 12.7, 12.7, band_col, "glow" if object_contact else "pad", n_sides=10, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 32.5 + y0_o, cz_o], np.float32), np.array([cx_o, 41.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 12.2, 5.8, body_col, "screen", n_sides=10, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 41.5 + y0_o, cz_o], np.float32), np.array([cx_o, 47.0 + y0_o, cz_o], np.float32), z_ax, x_ax, 5.6, 5.6, (180, 215, 240), "phalanx", n_sides=8, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 47.0 + y0_o, cz_o], np.float32), np.array([cx_o, 53.0 + y0_o, cz_o], np.float32), z_ax, x_ax, 6.4, 6.2, cap_col, "phalanx", n_sides=8, oval_z=1.0, add_caps=True))
        elif "GLASS" in obj or "JAR" in obj or "CUP" in obj:
            # Flared cylindrical glass tumbler with crystal base, inner aqua liquid, bright lip & PTH ring
            base_col = (52, 118, 152)
            fluid_col = (64, 208, 242) if object_contact else (48, 138, 178)
            wall_col = (145, 224, 248) if object_contact else (98, 162, 196)
            rim_col = _blend_rgb((64, 245, 198), accent, 0.35 + 0.25 * pulse_phase) if object_contact else (112, 185, 220)
            cx_o, cz_o = 1.5 + float(reach_off[0]), 22.5 + float(reach_off[2])
            y0_o = float(reach_off[1])
            faces.extend(cls._prism_along_axis(np.array([cx_o, 6.5 + y0_o, cz_o], np.float32), np.array([cx_o, 11.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 10.6, 11.6, base_col, "exo", n_sides=10, oval_z=1.0, add_base_cap=True))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 11.5 + y0_o, cz_o], np.float32), np.array([cx_o, 34.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 11.6, 12.8, fluid_col, "screen", n_sides=10, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 34.5 + y0_o, cz_o], np.float32), np.array([cx_o, 45.5 + y0_o, cz_o], np.float32), z_ax, x_ax, 12.8, 13.7, wall_col, "screen", n_sides=10, oval_z=1.0))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 45.5 + y0_o, cz_o], np.float32), np.array([cx_o, 47.8 + y0_o, cz_o], np.float32), z_ax, x_ax, 13.7, 14.0, (226, 244, 255), "phalanx", n_sides=10, oval_z=1.0, add_caps=True))
            faces.extend(cls._prism_along_axis(np.array([cx_o, 23.0 + y0_o, cz_o], np.float32), np.array([cx_o, 26.8 + y0_o, cz_o], np.float32), z_ax, x_ax, 13.2, 13.2, rim_col, "glow" if object_contact else "pad", n_sides=10, oval_z=1.0))
        elif "SPOON" in obj or "KEY" in obj:
            # Contoured ergonomic metallic spoon gripped laterally between Thumb(D3) and Index(D5)
            stem_col = (205, 218, 234) if not object_contact else _blend_rgb((246, 206, 98), accent, 0.25)
            grip_col = _blend_rgb((64, 240, 195), accent, 0.35 + 0.2 * pulse_phase) if object_contact else (88, 136, 172)
            bowl_col = (212, 226, 242) if not object_contact else (255, 224, 126)
            p_end = np.array([3.5, 11.5, 22.8], np.float32) + reach_off
            p_pinch0 = np.array([13.0, 22.5, 21.0], np.float32) + reach_off
            p_pinch1 = np.array([18.5, 28.5, 20.0], np.float32) + reach_off
            p_neck = np.array([26.5, 38.0, 18.2], np.float32) + reach_off
            p_mid = np.array([34.5, 47.0, 16.5], np.float32) + reach_off
            p_tip = np.array([39.5, 52.5, 16.0], np.float32) + reach_off
            stem_dir = cls._unit(p_neck - p_end)
            s_norm = cls._unit(np.cross(stem_dir, y_ax))
            s_lat = cls._unit(np.cross(stem_dir, s_norm))
            faces.extend(cls._prism_along_axis(p_end, p_pinch0, s_norm, s_lat, 2.3, 2.0, stem_col, "knuckle", n_sides=6, oval_z=0.55, add_base_cap=True))
            faces.extend(cls._prism_along_axis(p_pinch0, p_pinch1, s_norm, s_lat, 2.5, 2.5, grip_col, "glow" if object_contact else "pad", n_sides=6, oval_z=0.65))
            faces.extend(cls._prism_along_axis(p_pinch1, p_neck, s_norm, s_lat, 1.9, 1.7, stem_col, "knuckle", n_sides=6, oval_z=0.50))
            faces.extend(cls._prism_along_axis(p_neck, p_mid, s_norm, s_lat, 2.2, 6.4, bowl_col, "phalanx", n_sides=10, oval_z=0.35))
            faces.extend(cls._prism_along_axis(p_mid, p_tip, s_norm, s_lat, 6.4, 2.0, bowl_col, "glow" if object_contact else "phalanx", n_sides=10, oval_z=0.35, add_caps=True))
        elif "BALL" in obj or "SPHER" in obj:
            # Multi-ring smooth 3D geodesic sphere with glowing equatorial PTH belt
            shell_a = (238, 118, 66) if not object_contact else _blend_rgb((250, 148, 68), accent, 0.25)
            shell_b = (212, 96, 52) if not object_contact else _blend_rgb((238, 128, 56), accent, 0.20)
            belt_col = _blend_rgb((72, 245, 200), accent, 0.35 + 0.25 * pulse_phase) if object_contact else (42, 52, 68)
            cx_o, cy_o, cz_o = 1.5 + float(reach_off[0]), 25.5 + float(reach_off[1]), 22.8 + float(reach_off[2])
            r_ball = 15.0
            thetas = (-1.38, -0.92, -0.30, 0.30, 0.92, 1.38)
            for idx_b in range(len(thetas) - 1):
                th0, th1 = thetas[idx_b], thetas[idx_b + 1]
                y0 = cy_o + r_ball * math.sin(th0)
                y1 = cy_o + r_ball * math.sin(th1)
                r0 = max(2.8, r_ball * math.cos(th0))
                r1 = max(2.8, r_ball * math.cos(th1))
                is_eq = (idx_b == 2)
                col_ring = belt_col if is_eq else (shell_a if idx_b % 2 == 0 else shell_b)
                cat_ring = ("glow" if (is_eq and object_contact) else "pad")
                faces.extend(
                    cls._prism_along_axis(
                        np.array([cx_o, y0, cz_o], np.float32),
                        np.array([cx_o, y1, cz_o], np.float32),
                        z_ax,
                        x_ax,
                        r0,
                        r1,
                        col_ring,
                        cat_ring,
                        n_sides=10,
                        oval_z=1.0,
                        add_base_cap=(idx_b == 0),
                        add_caps=(idx_b == len(thetas) - 2),
                    )
                )
        elif "CARD" in obj or "BADGE" in obj or "PLATE" in obj:
            # Flat smart/ID card gripped cleanly in Lumbrical Grasp (opposed thumb vs flat fingers)
            card_col = (44, 58, 86) if not object_contact else _blend_rgb((66, 134, 214), accent, 0.30)
            chip_col = (232, 188, 72) if not object_contact else (255, 216, 98)
            band_col = _blend_rgb((68, 245, 202), accent, 0.35 + 0.25 * pulse_phase) if object_contact else (92, 126, 168)
            cx_o, cy_o, cz_o = 3.2 + float(reach_off[0]), 28.5 + float(reach_off[1]), 21.8 + float(reach_off[2])
            faces.extend(cls._octa_plate_faces((cx_o, cy_o, cz_o), (12.6, 18.2, 1.6), card_col, "exo", chamfer=0.14, taper_back=1.0, taper_front=1.0))
            faces.extend(cls._octa_plate_faces((cx_o - 3.0, cy_o + 2.5, cz_o), (3.4, 3.0, 2.1), chip_col, "copper", chamfer=0.10, taper_back=1.0, taper_front=1.0))
            faces.extend(cls._octa_plate_faces((cx_o, cy_o - 4.2, cz_o), (13.0, 2.0, 2.1), band_col, "glow" if object_contact else "pad", chamfer=0.10, taper_back=1.0, taper_front=1.0))
        elif "CUBE" in obj or "BLOCK" in obj or "DIE" in obj:
            # Beveled metallic/amber precision calibration block pinched by Thumb, Index & Middle
            cube_col = (218, 174, 76) if not object_contact else _blend_rgb((252, 208, 92), accent, 0.28)
            band_col = _blend_rgb((68, 245, 202), accent, 0.35 + 0.25 * pulse_phase) if object_contact else (56, 72, 96)
            cx_o, cy_o, cz_o = 5.5 + float(reach_off[0]), 27.5 + float(reach_off[1]), 21.5 + float(reach_off[2])
            faces.extend(cls._octa_plate_faces((cx_o, cy_o, cz_o), (10.2, 10.2, 9.6), cube_col, "copper", chamfer=0.20, taper_back=0.94, taper_front=0.94))
            faces.extend(cls._octa_plate_faces((cx_o, cy_o, cz_o), (10.8, 2.2, 10.2), band_col, "glow" if object_contact else "exo", chamfer=0.20, taper_back=1.0, taper_front=1.0))

        # Subtle floating optical approach pad when approaching object pre-contact
        if faces and not object_contact:
            rx, rz = 1.5 + float(reach_off[0]), 22.5 + float(reach_off[2])
            ry_base = 2.5 + float(reach_off[1])
            ret_col = _blend_rgb((44, 58, 82), accent, 0.45 + 0.30 * pulse_phase)
            faces.extend(
                cls._prism_along_axis(
                    np.array([rx, ry_base, rz], np.float32),
                    np.array([rx, ry_base + 1.1, rz], np.float32),
                    z_ax,
                    x_ax,
                    15.5,
                    16.2,
                    ret_col,
                    "glow",
                    n_sides=8,
                    oval_z=1.0,
                )
            )
        return faces

    def _build_static_faces(
        self,
        detail: str,
        pal: Dict[str, Any],
        glow_col: Tuple[int, int, int],
        palm_pad_rgb: Tuple[int, int, int],
    ) -> Tuple[List[Hand3DFace], List[Hand3DFace]]:
        """Build static forearm cuff and palm/dorsal carapace + MCP knuckle geometry."""
        cuff_rgb = pal["cuff"]
        liner_rgb = pal["liner"]
        exo_rgb = pal["exo"]
        armor_rgb = pal["phalanx"]
        knuckle_rgb = pal["knuckle"]
        copper_rgb = pal["copper"]
        screen_rgb = pal["screen"]

        cuff_faces: List[Hand3DFace] = []
        palm_faces: List[Hand3DFace] = []

        if detail == "high":
            cuff_faces.extend(self._octa_plate_faces((0.0, -70.0, 0.0), (19.5, 6.5, 11.2), exo_rgb, "exo", chamfer=0.22))
            cuff_faces.extend(self._box_faces((15.5, -67.0, -3.5), (5.2, 8.5, 8.0), armor_rgb, "phalanx", taper_top=0.92))
            cuff_faces.extend(self._box_faces((-15.5, -67.0, -3.5), (5.2, 8.5, 8.0), armor_rgb, "phalanx", taper_top=0.92))
            cuff_faces.extend(self._octa_plate_faces((0.0, -61.5, 0.0), (18.8, 2.2, 10.6), cuff_rgb, "cuff", chamfer=0.25))

            cuff_faces.extend(self._box_faces((0.0, -51.5, 0.0), (13.8, 9.2, 8.2), liner_rgb, "liner", taper_top=1.02))
            for my in (-56.0, -50.5, -45.5):
                cuff_faces.extend(self._box_faces((0.0, my, -8.8), (8.2, 1.5, 0.9), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((-6.8, -51.5, -8.5), (1.3, 6.8, 0.8), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((6.8, -51.5, -8.5), (1.3, 6.8, 0.8), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((14.6, -52.5, 0.0), (2.2, 4.8, 4.5), copper_rgb, "copper"))
            cuff_faces.extend(self._box_faces((-14.6, -52.5, 0.0), (2.2, 4.8, 4.5), copper_rgb, "copper"))
            cuff_faces.extend(self._box_faces((0.0, -49.5, 8.6), (11.5, 6.5, 1.0), glow_col, "glow"))

            cuff_faces.extend(self._octa_plate_faces((0.0, -41.5, 0.0), (18.4, 2.2, 10.2), cuff_rgb, "cuff", chamfer=0.25))
            cuff_faces.extend(self._octa_plate_faces((0.0, -33.5, -1.5), (17.5, 6.2, 9.5), exo_rgb, "exo", chamfer=0.24, taper_back=0.86))
            cuff_faces.extend(self._octa_plate_faces((-1.5, -34.2, -10.6), (9.5, 4.8, 1.4), (58, 66, 82), "exo", chamfer=0.22))
            cuff_faces.extend(self._box_faces((8.5, -33.5, -11.4), (5.5, 1.2, 0.9), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((8.5, -29.2, -11.4), (5.5, 1.2, 0.9), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((13.0, -31.3, -11.4), (1.3, 3.3, 0.9), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((0.0, -34.0, 9.4), (15.0, 5.2, 1.4), cuff_rgb, "cuff"))
            cuff_faces.extend(self._box_faces((0.0, -24.5, 0.0), (13.8, 3.2, 7.6), liner_rgb, "liner"))
        else:
            cuff_faces.extend(self._box_faces((0.0, -33.5, 0.0), (18.2, 6.5, 9.0), cuff_rgb, "cuff", taper_top=1.04))
            cuff_faces.extend(self._box_faces((4.5, -31.0, -9.6), (9.0, 2.6, 1.2), glow_col, "glow"))
            cuff_faces.extend(self._box_faces((0.0, -27.0, 9.5), (14.5, 2.0, 1.2), glow_col, "glow"))

        palm_faces.extend(self._box_faces((-0.5, 0.5, 0.5), (22.8, 20.5, 7.2), liner_rgb, "liner", taper_top=0.98))
        palm_faces.extend(self._box_faces((12.0, -16.5, -5.8), (3.8, 2.5, 2.0), copper_rgb, "copper"))
        palm_faces.extend(self._box_faces((-12.0, -16.5, -5.8), (3.8, 2.5, 2.0), copper_rgb, "copper"))
        palm_faces.extend(self._box_faces((0.0, -17.0, -6.2), (10.5, 1.4, 1.2), glow_col, "glow"))

        if detail == "high":
            palm_faces.extend(
                self._octa_plate_faces((-0.5, 0.5, -7.2), (21.5, 17.5, 2.4), exo_rgb, "exo", chamfer=0.26, taper_back=0.84)
            )
            palm_faces.extend(
                self._octa_plate_faces((-0.5, 0.2, -9.4), (18.2, 14.2, 2.0), armor_rgb, "phalanx", chamfer=0.28, taper_back=0.82)
            )
            palm_faces.extend(
                self._octa_plate_faces((-0.5, 0.5, -11.3), (7.8, 5.4, 0.8), screen_rgb, "screen", chamfer=0.20, taper_back=0.90)
            )
        else:
            palm_faces.extend(self._box_faces((-0.5, 0.5, -7.2), (20.8, 16.5, 2.2), exo_rgb, "exo", taper_top=0.92))
            palm_faces.extend(self._box_faces((-0.5, 0.2, -9.4), (17.5, 13.5, 1.8), armor_rgb, "phalanx", taper_top=0.92))
            palm_faces.extend(self._box_faces((-0.5, 0.5, -11.2), (7.4, 5.0, 0.8), screen_rgb, "screen"))
        palm_faces.extend(self._box_faces((-0.5, -5.0, -11.4), (6.4, 0.9, 0.6), glow_col, "glow"))
        palm_faces.extend(self._box_faces((-0.5, 2.5, 8.4), (17.0, 13.0, 1.4), palm_pad_rgb, "pad", taper_top=0.94))
        if detail == "high":
            palm_faces.extend(self._octa_plate_faces((20.8, -5.0, 2.2), (6.4, 8.8, 6.2), exo_rgb, "exo", chamfer=0.25))
            palm_faces.extend(self._octa_plate_faces((21.5, -4.5, -4.4), (4.6, 6.6, 1.6), armor_rgb, "phalanx", chamfer=0.26))

        for bx, by, bz, r_base in (
            (16.2, 23.0, 0.6, 5.5),
            (5.0, 24.8, 1.2, 5.7),
            (-6.6, 23.6, 0.4, 5.3),
            (-17.6, 20.6, -0.8, 4.6),
        ):
            palm_faces.extend(
                self._box_faces((bx, by - 0.5, bz), (r_base * 0.95, r_base * 0.85, r_base * 0.88), exo_rgb, "exo")
            )
            if detail == "high":
                palm_faces.extend(
                    self._octa_plate_faces(
                        (bx, by - 0.5, bz - r_base * 0.92),
                        (r_base * 0.82, r_base * 0.78, 2.0),
                        knuckle_rgb,
                        "knuckle",
                        chamfer=0.30,
                        taper_back=0.76,
                    )
                )
                palm_faces.extend(
                    self._box_faces((bx, by + 2.8, bz - r_base * 0.82), (r_base * 0.42, 0.8, 0.6), glow_col, "glow")
                )
            else:
                palm_faces.extend(
                    self._box_faces((bx, by - 0.5, bz - r_base * 0.92), (r_base * 0.78, r_base * 0.72, 1.8), knuckle_rgb, "knuckle")
                )

        return cuff_faces, palm_faces

    def _build_finger_faces(
        self,
        angles_deg: Tuple[float, float, float, float, float],
        detail: str,
        pal: Dict[str, Any],
        glow_col: Tuple[int, int, int],
        palm_pad_rgb: Tuple[int, int, int],
    ) -> Tuple[List[Hand3DFace], List[Tuple[np.ndarray, float]]]:
        """Build articulated 4 long digits + 2-DOF opposable thumb + tendon paths in local wrist space."""
        th, ix, md, rg, pk = angles_deg
        liner_rgb = pal["liner"]
        exo_rgb = pal["exo"]
        armor_rgb = pal["phalanx"]
        copper_rgb = pal["copper"]

        finger_specs = [
            ("Index", ix, np.array([16.2, 23.0, 0.6], np.float32), -5.0, (22.0, 15.0, 11.2), (5.5, 4.7, 4.1, 3.5), 11.5, 1),
            ("Middle", md, np.array([5.0, 24.8, 1.2], np.float32), -1.0, (24.5, 16.5, 12.0), (5.7, 4.8, 4.2, 3.6), 4.0, 0),
            ("Ring", rg, np.array([-6.6, 23.6, 0.4], np.float32), 3.0, (22.5, 15.2, 11.2), (5.3, 4.5, 3.9, 3.3), -4.0, 0),
            ("Pinky", pk, np.array([-17.6, 20.6, -0.8], np.float32), 7.5, (17.5, 12.2, 9.2), (4.6, 3.9, 3.4, 2.9), -11.5, 0),
        ]

        finger_faces: List[Hand3DFace] = []
        tendons: List[Tuple[np.ndarray, float]] = []
        world_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        world_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        tendon_start_y = -39.0 if detail == "high" else -25.0

        for _, deg, base, splay_deg, lens, rads, spool_x, idx_led_side in finger_specs:
            t = self._rot_axis(world_y.copy(), world_z, math.radians(splay_deg))
            p = world_z.copy()
            lat = self._unit(np.cross(t, p))

            total_rad = (deg / 180.0) * math.radians(208.0)
            joint_angles = (0.43 * total_rad, 0.37 * total_rad, 0.20 * total_rad)
            pos = base.copy()
            tendon_pts = [np.array([spool_x, tendon_start_y, 9.8], dtype=np.float32), base + p * (rads[0] + 1.0)]

            for seg_i, (seg_len, dth) in enumerate(zip(lens, joint_angles)):
                t = self._unit(self._rot_axis(t, lat, dth))
                p = self._unit(self._rot_axis(p, lat, dth))
                nxt = pos + t * seg_len
                r0, r1 = rads[seg_i], rads[seg_i + 1]
                finger_faces.extend(
                    self._bionic_segment_faces(
                        pos,
                        nxt,
                        t,
                        p,
                        lat,
                        r0,
                        r1,
                        armor_rgb=armor_rgb,
                        core_rgb=liner_rgb,
                        exo_rgb=exo_rgb,
                        copper_rgb=copper_rgb,
                        pad_rgb=palm_pad_rgb,
                        glow_col=glow_col,
                        is_distal=(seg_i == 2),
                        led_side=(idx_led_side if seg_i == 0 else 0),
                        detail=detail,
                    )
                )
                tendon_pts.append(nxt + p * (r1 + 0.8))
                pos = nxt

            tendons.append((np.stack(tendon_pts, axis=0), deg))

        # Opposable 2-DOF Mechanical Thumb (Pin D3)
        th_base = np.array([22.8, -1.5, 4.2], dtype=np.float32)
        opp_frac = min(1.0, th / 95.0)
        t_th = self._unit(np.array([0.80, 0.62, 0.22], dtype=np.float32))
        p_th = self._unit(np.array([-0.52, 0.20, 0.83], dtype=np.float32))
        opp_axis = self._unit(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        opp_rad = opp_frac * math.radians(56.0)
        t_th = self._unit(self._rot_axis(t_th, opp_axis, -opp_rad))
        p_th = self._unit(self._rot_axis(p_th, opp_axis, -opp_rad))
        lat_th = self._unit(np.cross(t_th, p_th))

        th_curl = (th / 180.0) * math.radians(150.0)
        th_joints = (0.35 * th_curl, 0.35 * th_curl, 0.30 * th_curl)
        th_lens = (16.5, 14.0, 11.0)
        th_rads = (6.0, 5.2, 4.6, 3.9)

        pos = th_base.copy()
        th_tendon = [np.array([18.0, tendon_start_y, 9.8], dtype=np.float32), th_base + p_th * 5.8]
        for seg_i, (seg_len, dth) in enumerate(zip(th_lens, th_joints)):
            t_th = self._unit(self._rot_axis(t_th, lat_th, dth))
            p_th = self._unit(self._rot_axis(p_th, lat_th, dth))
            nxt = pos + t_th * seg_len
            finger_faces.extend(
                self._bionic_segment_faces(
                    pos,
                    nxt,
                    t_th,
                    p_th,
                    lat_th,
                    th_rads[seg_i],
                    th_rads[seg_i + 1],
                    armor_rgb=armor_rgb,
                    core_rgb=liner_rgb,
                    exo_rgb=exo_rgb,
                    copper_rgb=copper_rgb,
                    pad_rgb=palm_pad_rgb,
                    glow_col=glow_col,
                    is_distal=(seg_i == 2),
                    led_side=(1 if seg_i == 0 else 0),
                    detail=detail,
                )
            )
            th_tendon.append(nxt + p_th * (th_rads[seg_i + 1] + 0.8))
            pos = nxt

        tendons.insert(0, (np.stack(th_tendon, axis=0), th))
        return finger_faces, tendons

    def build_scene(
        self,
        angles_deg: Sequence[float],
        state_label: str = "REST",
        detail: str = "high",
        style_name: str = "Mecha Ceramic",
        wrist_pose: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        pulse_phase: float = 0.5,
        target_object: str = "NONE",
        object_contact: bool = False,
        grip_progress: float = 1.0,
        t_anim: float = 0.0,
    ) -> Tuple[List[Hand3DFace], List[Tuple[np.ndarray, float]], Tuple[int, int, int]]:
        """
        Build the multi-layer ceramic-armor & cybernetic-core 3D hand + tendon splines.
        `wrist_pose` = `(pitch_deg, roll_deg, yaw_deg, hover_y)` articulates the wrist gimbal.
        """
        if len(angles_deg) != 5:
            angles_deg = list(angles_deg)[:5] + [12.0] * max(0, 5 - len(angles_deg))

        ang_tup = tuple(max(0.0, min(180.0, float(a))) for a in angles_deg)
        pal = STYLE_PRESETS.get(style_name, STYLE_PRESETS["Mecha Ceramic"])
        accent = _resolve_state_accent(state_label, style_name)
        glow_col = _blend_rgb(accent, (255, 255, 255), 0.22 * pulse_phase)
        palm_pad_rgb = _blend_rgb(pal["palm_pad"], accent, 0.28 + 0.14 * pulse_phase)

        cuff_faces, wrist_faces = self._build_static_faces(detail, pal, glow_col, palm_pad_rgb)
        finger_faces, tendons = self._build_finger_faces(ang_tup, detail, pal, glow_col, palm_pad_rgb)  # type: ignore[arg-type]
        wrist_faces.extend(finger_faces)

        if target_object and target_object.upper() not in ("NONE", "", "IDLE"):
            wrist_faces.extend(
                self._build_target_object_faces(
                    target_object,
                    object_contact,
                    accent,
                    pulse_phase,
                    grip_progress=grip_progress,
                    t_anim=t_anim,
                )
            )

        # Apply articulated wrist gimbal rotation + levitation hover (batched NumPy transform)
        w_pitch, w_roll, w_yaw, hover_y = wrist_pose
        if abs(w_pitch) > 1e-3 or abs(w_roll) > 1e-3 or abs(w_yaw) > 1e-3 or abs(hover_y) > 1e-3:
            pivot = np.array([0.0, -24.0, 0.0], dtype=np.float32)
            w_rot_distal_T = self.compute_wrist_matrix(w_pitch, w_roll, w_yaw).T
            w_rot_cuff_T = self.compute_wrist_matrix(w_pitch * 0.25, w_roll * 0.25, w_yaw * 0.25).T
            hover_vec = np.array([0.0, float(hover_y), 0.0], dtype=np.float32)
            hover_cuff = np.array([0.0, float(hover_y) * 0.50, 0.0], dtype=np.float32)

            if wrist_faces:
                w_all = ((np.stack([f.verts for f in wrist_faces], axis=0) - pivot) @ w_rot_distal_T) + pivot + hover_vec
                for f, new_v in zip(wrist_faces, w_all):
                    f.verts = new_v
            if cuff_faces:
                c_all = ((np.stack([f.verts for f in cuff_faces], axis=0) - pivot) @ w_rot_cuff_T) + pivot + hover_cuff
                for f, new_v in zip(cuff_faces, c_all):
                    f.verts = new_v
            for idx_t in range(len(tendons)):
                t_pts, t_deg = tendons[idx_t]
                t_transformed = t_pts.copy()
                t_transformed[0] = ((t_transformed[0] - pivot) @ w_rot_cuff_T) + pivot + hover_cuff
                t_transformed[1:] = ((t_transformed[1:] - pivot) @ w_rot_distal_T) + pivot + hover_vec
                tendons[idx_t] = (t_transformed, t_deg)

        faces = cuff_faces + wrist_faces
        return faces, tendons, accent

    def build_scene_arrays(
        self,
        angles_deg: Sequence[float],
        state_label: str = "REST",
        detail: str = "high",
        style_name: str = "Mecha Ceramic",
        wrist_pose: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        pulse_phase: float = 0.5,
        target_object: str = "NONE",
        object_contact: bool = False,
        grip_progress: float = 1.0,
        t_anim: float = 0.0,
        quantize_angles: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[np.ndarray, float]], Tuple[int, int, int]]:
        """
        Cached, vectorized counterpart of `build_scene(...)` returning packed NumPy arrays
        `(verts_all, rgb_all, cat_all, tendons, accent)`.
        """
        if len(angles_deg) != 5:
            angles_deg = list(angles_deg)[:5] + [12.0] * max(0, 5 - len(angles_deg))

        ang_raw = tuple(max(0.0, min(180.0, float(a))) for a in angles_deg)
        pal = STYLE_PRESETS.get(style_name, STYLE_PRESETS["Mecha Ceramic"])
        accent = _resolve_state_accent(state_label, style_name)
        glow_col = _blend_rgb(accent, (255, 255, 255), 0.22 * pulse_phase)
        palm_pad_rgb = _blend_rgb(pal["palm_pad"], accent, 0.28 + 0.14 * pulse_phase)

        # 1. Static Forearm Cuff + Palm Chassis + Knuckles cache
        s_key = (detail, style_name)
        s_entry = self._static_cache.get(s_key)
        if s_entry is None:
            cf, pf = self._build_static_faces(detail, pal, glow_col, palm_pad_rgb)
            c_v, c_rgb, c_cat = _faces_to_arrays(cf)
            p_v, p_rgb, p_cat = _faces_to_arrays(pf)
            s_entry = (c_v, c_rgb, c_cat, p_v, p_rgb, p_cat)
            self._static_cache[s_key] = s_entry
        c_v_base, c_rgb_base, c_cat, p_v_base, p_rgb_base, p_cat = s_entry

        # 2. Articulated Finger Phalanges + Tendons cache (quantized to 0.25 deg)
        if quantize_angles:
            ang_key_tup = tuple(round(a * 4.0) / 4.0 for a in ang_raw)
        else:
            ang_key_tup = tuple(round(a, 6) for a in ang_raw)
        f_key = (ang_key_tup, detail, style_name)
        f_entry = self._finger_cache.get(f_key)
        if f_entry is None:
            ff, f_tendons = self._build_finger_faces(ang_key_tup, detail, pal, glow_col, palm_pad_rgb)  # type: ignore[arg-type]
            f_v, f_rgb, f_cat = _faces_to_arrays(ff)
            if len(self._finger_cache) >= 256:
                del self._finger_cache[next(iter(self._finger_cache))]
            f_entry = (f_v, f_rgb, f_cat, f_tendons)
            self._finger_cache[f_key] = f_entry
        f_v_base, f_rgb_base, f_cat, f_tendons_base = f_entry

        # Update dynamic pulse colors via NumPy masks on shallow RGB copies
        glow_arr = np.array(glow_col, dtype=np.float32)
        pad_arr = np.array(palm_pad_rgb, dtype=np.float32)

        c_rgb = c_rgb_base.copy()
        c_rgb[c_cat == CAT_GLOW] = glow_arr

        p_rgb = p_rgb_base.copy()
        p_rgb[p_cat == CAT_GLOW] = glow_arr
        p_rgb[p_cat == CAT_PAD] = pad_arr

        f_rgb = f_rgb_base.copy()
        f_rgb[f_cat == CAT_GLOW] = glow_arr
        f_rgb[f_cat == CAT_PAD] = pad_arr

        distal_v_parts: List[np.ndarray] = [p_v_base, f_v_base]
        distal_rgb_parts: List[np.ndarray] = [p_rgb, f_rgb]
        distal_cat_parts: List[np.ndarray] = [p_cat, f_cat]

        # 3. Optional 3D Target Object cache
        obj_u = (target_object or "NONE").upper()
        if obj_u not in ("NONE", "", "IDLE"):
            q_gp = round(float(grip_progress), 2) if quantize_angles else float(grip_progress)
            q_pulse = round(float(pulse_phase) * 16.0) if quantize_angles else float(pulse_phase)
            p_eval = (q_pulse / 16.0) if quantize_angles else float(pulse_phase)
            o_key = (obj_u, bool(object_contact), q_gp, accent, q_pulse)
            o_entry = self._obj_cache.get(o_key)
            if o_entry is None:
                of = self._build_target_object_faces(
                    obj_u,
                    bool(object_contact),
                    accent,
                    p_eval,
                    grip_progress=q_gp,
                    t_anim=0.0,
                )
                o_v, o_rgb, o_cat = _faces_to_arrays(of)
                if len(self._obj_cache) >= 128:
                    del self._obj_cache[next(iter(self._obj_cache))]
                o_entry = (o_v, o_rgb, o_cat)
                self._obj_cache[o_key] = o_entry
            o_v_base, o_rgb_base, o_cat = o_entry
            if len(o_v_base) > 0:
                if not object_contact and abs(t_anim) > 1e-6:
                    o_v_use = o_v_base.copy()
                    o_v_use[:, :, 1] += float(1.4 * math.sin(t_anim * 2.6))
                else:
                    o_v_use = o_v_base
                distal_v_parts.append(o_v_use)
                distal_rgb_parts.append(o_rgb_base)
                distal_cat_parts.append(o_cat)

        distal_v = np.concatenate(distal_v_parts, axis=0)
        distal_rgb = np.concatenate(distal_rgb_parts, axis=0)
        distal_cat = np.concatenate(distal_cat_parts, axis=0)

        # 4. Batched wrist gimbal rotation + hover translation
        w_pitch, w_roll, w_yaw, hover_y = wrist_pose
        tendons: List[Tuple[np.ndarray, float]] = [(tp.copy(), td) for tp, td in f_tendons_base]
        if abs(w_pitch) > 1e-3 or abs(w_roll) > 1e-3 or abs(w_yaw) > 1e-3 or abs(hover_y) > 1e-3:
            pivot = np.array([0.0, -24.0, 0.0], dtype=np.float32)
            w_rot_distal_T = self.compute_wrist_matrix(w_pitch, w_roll, w_yaw).T
            w_rot_cuff_T = self.compute_wrist_matrix(w_pitch * 0.25, w_roll * 0.25, w_yaw * 0.25).T
            hover_vec = np.array([0.0, float(hover_y), 0.0], dtype=np.float32)
            hover_cuff = np.array([0.0, float(hover_y) * 0.50, 0.0], dtype=np.float32)

            c_v = ((c_v_base - pivot) @ w_rot_cuff_T) + pivot + hover_cuff
            distal_v = ((distal_v - pivot) @ w_rot_distal_T) + pivot + hover_vec
            for idx_t in range(len(tendons)):
                t_pts, t_deg = tendons[idx_t]
                t_pts[0] = ((t_pts[0] - pivot) @ w_rot_cuff_T) + pivot + hover_cuff
                t_pts[1:] = ((t_pts[1:] - pivot) @ w_rot_distal_T) + pivot + hover_vec
        else:
            c_v = c_v_base

        verts_all = np.concatenate([c_v, distal_v], axis=0)
        rgb_all = np.concatenate([c_rgb, distal_rgb], axis=0)
        cat_all = np.concatenate([c_cat, distal_cat], axis=0)
        return verts_all, rgb_all, cat_all, tendons, accent

    def project_arrays(
        self,
        verts_all: np.ndarray,
        rgb_all: np.ndarray,
        cat_all: np.ndarray,
        azim_deg: float = -142.0,
        elev_deg: float = 16.0,
        cam_dist: float = 290.0,
        cx: float = 0.0,
        cy: float = 0.0,
        scale: float = 1.0,
        y_shift: float = 4.0,
        accent: Tuple[int, int, int] = (56, 208, 255),
        pulse_phase: float = 0.5,
        style_name: str = "Mecha Ceramic",
        roll_deg: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rotation, backface-cull, Z-sort, perspective projection, and PBR shading."""
        rot = self.compute_camera_matrix(azim_deg, elev_deg, roll_deg=roll_deg)
        if len(verts_all) == 0:
            return np.empty((0, 4, 2), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), rot

        pal = STYLE_PRESETS.get(style_name, STYLE_PRESETS["Mecha Ceramic"])
        spec_boost = float(pal["spec_boost"])
        armor_amb = float(pal["armor_ambient"])
        shift_vec = np.array([0.0, float(y_shift), 0.0], dtype=np.float32)

        vr = (verts_all - shift_vec) @ rot.T
        normals = np.cross(vr[:, 1, :] - vr[:, 0, :], vr[:, 2, :] - vr[:, 0, :])
        n_len = np.linalg.norm(normals, axis=1)
        vis_idx = np.flatnonzero(n_len >= 1e-6)
        if len(vis_idx) == 0:
            return np.empty((0, 4, 2), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), rot

        n_unit = normals[vis_idx] / n_len[vis_idx, None]
        front_mask = n_unit[:, 2] > -0.06
        vis_idx = vis_idx[front_mask]
        if len(vis_idx) == 0:
            return np.empty((0, 4, 2), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), rot

        vr_v = vr[vis_idx]
        n_v = n_unit[front_mask]
        z_avg = vr_v[:, :, 2].mean(axis=1)
        order = np.argsort(z_avg)
        vis_idx = vis_idx[order]
        vr_v = vr_v[order]
        n_v = n_v[order]

        persp = cam_dist / np.maximum(65.0, cam_dist - vr_v[:, :, 2])
        sx = cx + vr_v[:, :, 0] * scale * persp
        sy = cy - vr_v[:, :, 1] * scale * persp
        pts2d_sorted = np.stack([sx, sy], axis=2).astype(np.float32)

        dk = np.maximum(0.0, n_v @ self.key_light)
        dc = np.maximum(0.0, n_v[:, 2])
        dr = np.maximum(0.0, n_v @ self.rim_light)
        sd = np.maximum(0.0, n_v @ self.half_cam)
        fresnel = (1.0 - dc) ** 2.4

        f_rgb = rgb_all[vis_idx]
        f_cat = cat_all[vis_idx]
        acc_vec = np.array(accent, dtype=np.float32)
        out_rgb = np.empty_like(f_rgb, dtype=np.float32)

        # Glow
        m = f_cat == CAT_GLOW
        if np.any(m):
            boost = np.float32(0.88 + 0.16 * pulse_phase)
            out_rgb[m] = f_rgb[m] * boost + np.float32(45.0 * pulse_phase)

        # Phalanx & Knuckle
        m = (f_cat == CAT_PHALANX) | (f_cat == CAT_KNUCKLE)
        if np.any(m):
            sh = np.minimum(1.06, armor_amb + 0.44 * dc[m] + 0.24 * dk[m] + 0.10 * dr[m])[:, None]
            sp = ((sd[m] ** 18) * (24.0 * spec_boost))[:, None]
            rim = (fresnel[m] * 0.10)[:, None]
            out_rgb[m] = f_rgb[m] * sh + sp + acc_vec[None, :] * rim

        # Copper
        m = f_cat == CAT_COPPER
        if np.any(m):
            sh = np.minimum(1.12, 0.34 + 0.56 * dc[m] + 0.28 * dk[m])[:, None]
            sp = (sd[m] ** 26) * 68.0
            sp_rgb = np.stack([sp, sp * 0.65, sp * 0.35], axis=1)
            out_rgb[m] = f_rgb[m] * sh + sp_rgb

        # Screen
        m = f_cat == CAT_SCREEN
        if np.any(m):
            sh = np.minimum(1.08, 0.36 + 0.48 * dc[m] + 0.18 * dk[m])[:, None]
            sp = ((sd[m] ** 32) * 54.0)[:, None]
            out_rgb[m] = f_rgb[m] * sh + sp + acc_vec[None, :] * np.float32(0.12)

        # Pad
        m = f_cat == CAT_PAD
        if np.any(m):
            sh = np.minimum(1.12, 0.32 + 0.52 * dc[m] + 0.24 * dk[m])[:, None]
            sp = ((sd[m] ** 14) * 20.0)[:, None]
            out_rgb[m] = f_rgb[m] * sh + sp

        # Other (cuff, liner, exo)
        m = (f_cat == CAT_OTHER)
        if np.any(m):
            sh = np.minimum(1.10, 0.24 + 0.58 * dc[m] + 0.26 * dk[m])[:, None]
            sp = ((sd[m] ** 16) * (28.0 * spec_boost))[:, None]
            rim = (fresnel[m] * 0.22)[:, None]
            out_rgb[m] = f_rgb[m] * sh + sp + acc_vec[None, :] * rim

        rgb_lit_sorted = np.clip(out_rgb, 8.0, 255.0).astype(np.uint8)
        return pts2d_sorted, rgb_lit_sorted, rot

    def project_faces(
        self,
        faces: List[Hand3DFace],
        azim_deg: float = -142.0,
        elev_deg: float = 16.0,
        cam_dist: float = 290.0,
        cx: float = 0.0,
        cy: float = 0.0,
        scale: float = 1.0,
        y_shift: float = 4.0,
        accent: Tuple[int, int, int] = (56, 208, 255),
        pulse_phase: float = 0.5,
        style_name: str = "Mecha Ceramic",
        roll_deg: float = 0.0,
    ) -> Tuple[List[Tuple[np.ndarray, Tuple[int, int, int], float]], np.ndarray]:
        """Rotate, apply studio ceramic PBR-style shading, backface-cull, and project far-to-near."""
        rot = self.compute_camera_matrix(azim_deg, elev_deg, roll_deg=roll_deg)
        pal = STYLE_PRESETS.get(style_name, STYLE_PRESETS["Mecha Ceramic"])
        spec_boost = float(pal["spec_boost"])
        armor_amb = float(pal["armor_ambient"])
        shift_vec = np.array([0.0, float(y_shift), 0.0], dtype=np.float32)

        if not faces:
            return [], rot

        verts_all = np.stack([f.verts for f in faces], axis=0)
        vr = (verts_all - shift_vec) @ rot.T
        normals = np.cross(vr[:, 1, :] - vr[:, 0, :], vr[:, 2, :] - vr[:, 0, :])
        n_len = np.linalg.norm(normals, axis=1)
        vis_idx = np.flatnonzero(n_len >= 1e-6)
        if len(vis_idx) == 0:
            return [], rot

        n_unit = normals[vis_idx] / n_len[vis_idx, None]
        front_mask = n_unit[:, 2] > -0.06
        vis_idx = vis_idx[front_mask]
        if len(vis_idx) == 0:
            return [], rot

        vr_v = vr[vis_idx]
        n_v = n_unit[front_mask]
        z_avg = vr_v[:, :, 2].mean(axis=1)
        order = np.argsort(z_avg)
        vis_idx = vis_idx[order]
        vr_v = vr_v[order]
        n_v = n_v[order]
        z_avg = z_avg[order]

        persp = cam_dist / np.maximum(65.0, cam_dist - vr_v[:, :, 2])
        sx = cx + vr_v[:, :, 0] * scale * persp
        sy = cy - vr_v[:, :, 1] * scale * persp
        pts2d_all = np.stack([sx, sy], axis=2)

        diff_key = np.maximum(0.0, n_v @ self.key_light).tolist()
        diff_cam = np.maximum(0.0, n_v[:, 2]).tolist()
        diff_rim = np.maximum(0.0, n_v @ self.rim_light).tolist()
        spec_dot = np.maximum(0.0, n_v @ self.half_cam).tolist()
        z_list = z_avg.tolist()
        acc0, acc1, acc2 = accent

        rendered: List[Tuple[np.ndarray, Tuple[int, int, int], float]] = []
        for k_i, face_idx in enumerate(vis_idx.tolist()):
            f = faces[face_idx]
            fr, fg, fb = f.rgb
            dk = diff_key[k_i]
            dc = diff_cam[k_i]
            dr = diff_rim[k_i]
            sd = spec_dot[k_i]
            fresnel = (1.0 - dc) ** 2.4

            cat = f.category
            if cat == "glow":
                # Vivid self-luminous electric LED strips & matrix nodes
                boost = 0.88 + 0.16 * pulse_phase
                r = fr * boost + 45.0 * pulse_phase
                g = fg * boost + 45.0 * pulse_phase
                b = fb * boost + 45.0 * pulse_phase
            elif cat in ("phalanx", "knuckle"):
                # Matte ceramic pearl-white / titanium plates with soft wrap lighting
                shade = min(1.06, armor_amb + 0.44 * dc + 0.24 * dk + 0.10 * dr)
                spec_add = (sd ** 18) * (24.0 * spec_boost)
                rim_term = fresnel * 0.10
                r = fr * shade + spec_add + acc0 * rim_term
                g = fg * shade + spec_add + acc1 * rim_term
                b = fb * shade + spec_add + acc2 * rim_term
            elif cat == "copper":
                # Metallic warm copper micro-servo coils & pins
                shade = min(1.12, 0.34 + 0.56 * dc + 0.28 * dk)
                spec_add = (sd ** 26) * 68.0
                r = fr * shade + spec_add
                g = fg * shade + spec_add * 0.65
                b = fb * shade + spec_add * 0.35
            elif cat == "screen":
                shade = min(1.08, 0.36 + 0.48 * dc + 0.18 * dk)
                spec_add = (sd ** 32) * 54.0
                r = fr * shade + spec_add + acc0 * 0.12
                g = fg * shade + spec_add + acc1 * 0.12
                b = fb * shade + spec_add + acc2 * 0.12
            elif cat == "pad":
                shade = min(1.12, 0.32 + 0.52 * dc + 0.24 * dk)
                spec_add = (sd ** 14) * 20.0
                r = fr * shade + spec_add
                g = fg * shade + spec_add
                b = fb * shade + spec_add
            else:
                # Deep gunmetal mechanical chassis & bevel trim with cyber rim bounce
                shade = min(1.10, 0.24 + 0.58 * dc + 0.26 * dk)
                spec_add = (sd ** 16) * (28.0 * spec_boost)
                rim_term = fresnel * 0.22
                r = fr * shade + spec_add + acc0 * rim_term
                g = fg * shade + spec_add + acc1 * rim_term
                b = fb * shade + spec_add + acc2 * rim_term

            rgb_lit = (
                8 if r < 8 else (255 if r > 255 else int(r)),
                8 if g < 8 else (255 if g > 255 else int(g)),
                8 if b < 8 else (255 if b > 255 else int(b)),
            )
            rendered.append((pts2d_all[k_i], rgb_lit, z_list[k_i]))

        return rendered, rot


_SHARED_3D_MODEL = ProstheticHand3DModel()
_TERM_MGRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
_RING_ANG_26 = np.linspace(0.0, 2.0 * math.pi, 26, endpoint=False)
_TERM_RING_PTS = np.stack(
    [np.cos(_RING_ANG_26) * 24.0, np.full_like(_RING_ANG_26, -68.0), np.sin(_RING_ANG_26) * 24.0],
    axis=1,
).astype(np.float32)
_STYLE_CACHE: Dict[Tuple[int, int, int, int, int, int], Style] = {}


def _get_halfblock_style(tr: int, tg: int, tb: int, br: int, bg: int, bb: int) -> Style:
    key = (tr & 0xFC, tg & 0xFC, tb & 0xFC, br & 0xFC, bg & 0xFC, bb & 0xFC)
    st = _STYLE_CACHE.get(key)
    if st is None:
        if len(_STYLE_CACHE) >= 4096:
            _STYLE_CACHE.clear()
        st = Style(color=Color.from_rgb(*key[:3]), bgcolor=Color.from_rgb(*key[3:]))
        _STYLE_CACHE[key] = st
    return st


def _get_pixel_grid(width_px: int, height_px: int) -> Tuple[np.ndarray, np.ndarray]:
    key = (width_px, height_px)
    grid = _TERM_MGRID_CACHE.get(key)
    if grid is None:
        yy, xx = np.mgrid[0:height_px, 0:width_px]
        grid = (xx.astype(np.float32) + 0.5, yy.astype(np.float32) + 0.5)
        _TERM_MGRID_CACHE[key] = grid
    return grid


def _rasterize_quad_buffer_arrays(
    pts2d_sorted: np.ndarray,
    rgb_lit_sorted: np.ndarray,
    rot: np.ndarray,
    tendons: Sequence[Tuple[np.ndarray, float]],
    width_px: int,
    height_px: int,
    cam_dist: float,
    cx: float,
    cy: float,
    scale: float,
    accent: Tuple[int, int, int],
    y_shift: float = 4.0,
    t_anim: float = 0.0,
    bg_rgb: Tuple[int, int, int] = (30, 36, 49),
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast array-backed rasterizer for sorted 3D quads + pulsing tendons."""
    rgb_buf = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    mask_buf = np.zeros((height_px, width_px), dtype=bool)
    px, py = _get_pixel_grid(width_px, height_px)

    dx_n = (px - cx) / max(1.0, width_px * 0.55)
    dy_n = (py - cy * 1.05) / max(1.0, height_px * 0.55)
    glow = np.exp(-2.4 * (dx_n * dx_n + dy_n * dy_n)) * (0.15 + 0.04 * math.sin(t_anim * 3.0))
    rgb_buf[:, :, 0] = np.clip(bg_rgb[0] + accent[0] * glow, 0, 255).astype(np.uint8)
    rgb_buf[:, :, 1] = np.clip(bg_rgb[1] + accent[1] * glow, 0, 255).astype(np.uint8)
    rgb_buf[:, :, 2] = np.clip(bg_rgb[2] + accent[2] * glow, 0, 255).astype(np.uint8)

    r2d, _ = _SHARED_3D_MODEL.project_points(_TERM_RING_PTS, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
    ring_col = _blend_rgb(bg_rgb, accent, 0.42)
    rx_i = np.rint(r2d[:, 0]).astype(np.int32)
    ry_i = np.rint(r2d[:, 1]).astype(np.int32)
    valid_r = (rx_i >= 0) & (rx_i < width_px) & (ry_i >= 0) & (ry_i < height_px)
    if np.any(valid_r):
        rgb_buf[ry_i[valid_r], rx_i[valid_r]] = ring_col

    if len(pts2d_sorted) > 0:
        # Unpack all quads into 2N triangles and precompute bounds vectorized
        t0 = np.concatenate([pts2d_sorted[:, 0, :], pts2d_sorted[:, 0, :]], axis=0)
        t1 = np.concatenate([pts2d_sorted[:, 1, :], pts2d_sorted[:, 2, :]], axis=0)
        t2 = np.concatenate([pts2d_sorted[:, 2, :], pts2d_sorted[:, 3, :]], axis=0)
        n_q = len(pts2d_sorted)
        tris = np.empty((2 * n_q, 3, 2), dtype=np.float32)
        tris[0::2, 0] = pts2d_sorted[:, 0]
        tris[0::2, 1] = pts2d_sorted[:, 1]
        tris[0::2, 2] = pts2d_sorted[:, 2]
        tris[1::2, 0] = pts2d_sorted[:, 0]
        tris[1::2, 1] = pts2d_sorted[:, 2]
        tris[1::2, 2] = pts2d_sorted[:, 3]
        tri_cols = np.repeat(rgb_lit_sorted, 2, axis=0)

        x0s = np.maximum(0, np.floor(tris[:, :, 0].min(axis=1)).astype(np.int32)).tolist()
        x1s = np.minimum(width_px, np.ceil(tris[:, :, 0].max(axis=1)).astype(np.int32) + 1).tolist()
        y0s = np.maximum(0, np.floor(tris[:, :, 1].min(axis=1)).astype(np.int32)).tolist()
        y1s = np.minimum(height_px, np.ceil(tris[:, :, 1].max(axis=1)).astype(np.int32) + 1).tolist()
        tri_pts_list = tris.tolist()

        for ti in range(len(tri_pts_list)):
            x0, x1 = x0s[ti], x1s[ti]
            y0, y1 = y0s[ti], y1s[ti]
            if x1 <= x0 or y1 <= y0:
                continue
            p0, p1, p2 = tri_pts_list[ti]
            p0x, p0y = p0
            p1x, p1y = p1
            p2x, p2y = p2
            subx = px[y0:y1, x0:x1]
            suby = py[y0:y1, x0:x1]
            e0 = (subx - p0x) * (p1y - p0y) - (suby - p0y) * (p1x - p0x)
            e1 = (subx - p1x) * (p2y - p1y) - (suby - p1y) * (p2x - p1x)
            e2 = (subx - p2x) * (p0y - p2y) - (suby - p2y) * (p0x - p2x)
            inside = ((e0 >= -0.05) & (e1 >= -0.05) & (e2 >= -0.05)) | ((e0 <= 0.05) & (e1 <= 0.05) & (e2 <= 0.05))
            if inside.any():
                rgb_buf[y0:y1, x0:x1][inside] = tri_cols[ti]
                mask_buf[y0:y1, x0:x1][inside] = True

    for t_idx, (pts3d, deg) in enumerate(tendons):
        t2d, tz = _SHARED_3D_MODEL.project_points(pts3d, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
        sx, sy = t2d[:, 0], t2d[:, 1]
        base_col = _blend_rgb((152, 174, 200), accent, 0.65 if deg >= 65.0 else 0.25)
        pulse_u = (t_anim * (1.8 if deg >= 65.0 else 0.8) + t_idx * 0.19) % 1.0
        n_segs = max(1, len(sx) - 1)
        seg_pos = pulse_u * n_segs

        for k in range(n_segs):
            if 0.5 * float(tz[k] + tz[k + 1]) <= 1.0:
                continue
            steps = max(2, int(max(abs(sx[k + 1] - sx[k]), abs(sy[k + 1] - sy[k])) * 1.4))
            xs = np.linspace(sx[k], sx[k + 1], steps)
            ys = np.linspace(sy[k], sy[k + 1], steps)
            for s_i, (xi, yi) in enumerate(zip(xs, ys)):
                ix_p, iy_p = int(round(float(xi))), int(round(float(yi)))
                if 0 <= ix_p < width_px and 0 <= iy_p < height_px:
                    u_here = k + s_i / max(1, steps - 1)
                    d_pulse = abs(u_here - seg_pos)
                    if d_pulse < 0.35:
                        p_col = _blend_rgb(base_col, (255, 255, 255), (1.0 - d_pulse / 0.35) * 0.90)
                    else:
                        p_col = base_col
                    rgb_buf[iy_p, ix_p] = p_col
                    mask_buf[iy_p, ix_p] = True

    return rgb_buf, mask_buf


def _rasterize_quad_buffer(
    rendered_faces: Sequence[Tuple[np.ndarray, Tuple[int, int, int], float]],
    rot: np.ndarray,
    tendons: Sequence[Tuple[np.ndarray, float]],
    width_px: int,
    height_px: int,
    cam_dist: float,
    cx: float,
    cy: float,
    scale: float,
    accent: Tuple[int, int, int],
    y_shift: float = 4.0,
    t_anim: float = 0.0,
    bg_rgb: Tuple[int, int, int] = (30, 36, 49),
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize sorted 3D quads + front-facing pulsing tendons + ambient studio backlight."""
    rgb_buf = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    mask_buf = np.zeros((height_px, width_px), dtype=bool)

    yy, xx = np.mgrid[0:height_px, 0:width_px]
    px = xx.astype(np.float32) + 0.5
    py = yy.astype(np.float32) + 0.5

    # Soft studio/holographic radial backlight behind hand (mask_buf stays False for clean --ascii)
    dx_n = (px - cx) / max(1.0, width_px * 0.55)
    dy_n = (py - cy * 1.05) / max(1.0, height_px * 0.55)
    glow = np.exp(-2.4 * (dx_n * dx_n + dy_n * dy_n)) * (0.15 + 0.04 * math.sin(t_anim * 3.0))
    rgb_buf[:, :, 0] = np.clip(bg_rgb[0] + accent[0] * glow, 0, 255).astype(np.uint8)
    rgb_buf[:, :, 1] = np.clip(bg_rgb[1] + accent[1] * glow, 0, 255).astype(np.uint8)
    rgb_buf[:, :, 2] = np.clip(bg_rgb[2] + accent[2] * glow, 0, 255).astype(np.uint8)

    # Subtle 3D base ring under forearm cuff (mask_buf untouched)
    ring_ang = np.linspace(0.0, 2.0 * math.pi, 26, endpoint=False)
    ring_pts = np.stack(
        [np.cos(ring_ang) * 24.0, np.full_like(ring_ang, -68.0), np.sin(ring_ang) * 24.0],
        axis=1,
    ).astype(np.float32)
    r2d, _ = _SHARED_3D_MODEL.project_points(ring_pts, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
    ring_col = _blend_rgb(bg_rgb, accent, 0.42)
    for k in range(len(r2d)):
        ix_p, iy_p = int(round(float(r2d[k, 0]))), int(round(float(r2d[k, 1])))
        if 0 <= ix_p < width_px and 0 <= iy_p < height_px:
            rgb_buf[iy_p, ix_p] = ring_col

    def _fill_tri(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, col: Tuple[int, int, int]) -> None:
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(width_px, int(math.ceil(max(p0[0], p1[0], p2[0]))) + 1)
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(height_px, int(math.ceil(max(p0[1], p1[1], p2[1]))) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        subx = px[y0:y1, x0:x1]
        suby = py[y0:y1, x0:x1]
        e0 = (subx - p0[0]) * (p1[1] - p0[1]) - (suby - p0[1]) * (p1[0] - p0[0])
        e1 = (subx - p1[0]) * (p2[1] - p1[1]) - (suby - p1[1]) * (p2[0] - p1[0])
        e2 = (subx - p2[0]) * (p0[1] - p2[1]) - (suby - p2[1]) * (p0[0] - p2[0])
        inside = ((e0 >= -0.05) & (e1 >= -0.05) & (e2 >= -0.05)) | ((e0 <= 0.05) & (e1 <= 0.05) & (e2 <= 0.05))
        if np.any(inside):
            patch = rgb_buf[y0:y1, x0:x1]
            patch[inside] = col
            mask_buf[y0:y1, x0:x1][inside] = True

    for pts, col, _ in rendered_faces:
        _fill_tri(pts[0], pts[1], pts[2], col)
        _fill_tri(pts[0], pts[2], pts[3], col)

    # Animated palmar flexor tendons — depth-gated so dorsal armor cleanly occludes palm cables
    for t_idx, (pts3d, deg) in enumerate(tendons):
        t2d, tz = _SHARED_3D_MODEL.project_points(pts3d, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
        sx, sy = t2d[:, 0], t2d[:, 1]
        base_col = _blend_rgb((152, 174, 200), accent, 0.65 if deg >= 65.0 else 0.25)
        pulse_u = (t_anim * (1.8 if deg >= 65.0 else 0.8) + t_idx * 0.19) % 1.0
        n_segs = max(1, len(sx) - 1)
        seg_pos = pulse_u * n_segs

        for k in range(n_segs):
            if 0.5 * float(tz[k] + tz[k + 1]) <= 1.0:
                continue
            steps = max(2, int(max(abs(sx[k + 1] - sx[k]), abs(sy[k + 1] - sy[k])) * 1.4))
            xs = np.linspace(sx[k], sx[k + 1], steps)
            ys = np.linspace(sy[k], sy[k + 1], steps)
            for s_i, (xi, yi) in enumerate(zip(xs, ys)):
                ix_p, iy_p = int(round(float(xi))), int(round(float(yi)))
                if 0 <= ix_p < width_px and 0 <= iy_p < height_px:
                    u_here = k + s_i / max(1, steps - 1)
                    d_pulse = abs(u_here - seg_pos)
                    if d_pulse < 0.35:
                        p_col = _blend_rgb(base_col, (255, 255, 255), (1.0 - d_pulse / 0.35) * 0.90)
                    else:
                        p_col = base_col
                    rgb_buf[iy_p, ix_p] = p_col
                    mask_buf[iy_p, ix_p] = True

    return rgb_buf, mask_buf


def render_3d_terminal_hand(
    angles: Sequence[float],
    state_label: str,
    unicode_mode: bool = True,
    azim_deg: float = -142.0,
    elev_deg: float = 16.0,
    width_cols: int = 24,
    rows_chars: int = 10,
    style_name: str = "Mecha Ceramic",
    t_anim: Optional[float] = None,
    target_object: str = "NONE",
    object_contact: bool = False,
    grip_progress: float = 1.0,
) -> Text:
    """
    Render a real 3D shaded articulated prosthetic hand model directly into Rich
    `Text` alongside live D3/D5/D6/D9/D10 servo readouts & material spec.
    Uses 24-bit RGB Unicode half-blocks (`\u2580`) when `unicode_mode=True`, or
    shaded luminance relief (` .:-=+*#%@`) under `--ascii`.
    """
    t_now = time.monotonic() if t_anim is None else float(t_anim)
    wrist_pose, pulse_phase, _ = compute_gesture_pose(state_label, t_now)
    # Subtle continuous camera parallax shimmer keeps the embedded cybernetic twin alive
    azim_live = azim_deg + 4.0 * math.sin(t_now * 0.65)
    elev_live = elev_deg + 1.8 * math.cos(t_now * 0.50)

    width_px = width_cols
    height_px = rows_chars * 2
    y_shift = 8.0
    scale = min(width_px / 92.0, height_px / 142.0) * 1.05
    cx = width_px * 0.52
    cy = height_px * 0.50
    cam_dist = 320.0
    preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS[STYLE_NAMES[0]])

    verts_all, rgb_all, cat_all, tendons, accent = _SHARED_3D_MODEL.build_scene_arrays(
        angles,
        state_label,
        detail="low",
        style_name=style_name,
        wrist_pose=wrist_pose,
        pulse_phase=pulse_phase,
        target_object=target_object,
        object_contact=object_contact,
        grip_progress=grip_progress,
        t_anim=t_now,
    )
    pts2d_sorted, rgb_lit_sorted, rot = _SHARED_3D_MODEL.project_arrays(
        verts_all,
        rgb_all,
        cat_all,
        azim_deg=azim_live,
        elev_deg=elev_live,
        cam_dist=cam_dist,
        cx=cx,
        cy=cy,
        scale=scale,
        y_shift=y_shift,
        accent=accent,
        pulse_phase=pulse_phase,
        style_name=style_name,
    )
    rgb_buf, mask_buf = _rasterize_quad_buffer_arrays(
        pts2d_sorted,
        rgb_lit_sorted,
        rot,
        tendons,
        width_px=width_px,
        height_px=height_px,
        cam_dist=cam_dist,
        cx=cx,
        cy=cy,
        scale=scale,
        accent=accent,
        y_shift=y_shift,
        t_anim=t_now,
        bg_rgb=preset["bg_rgb"],
    )

    th, ix, md, rg, pk = [max(0, min(180, int(round(a)))) for a in angles]
    digits = [
        ("D3  Thumb ", th),
        ("D5  Index ", ix),
        ("D6  Middle", md),
        ("D9  Ring  ", rg),
        ("D10 Pinky ", pk),
    ]
    mat_notes = [
        "Armor  : Ceramic + Gunmetal",
        "Core   : Cyan PCB + Copper",
        "Joints : Bellows + LEDs",
        f"Style  : {style_name:<14s}",
    ]

    out = Text()
    ascii_ramp = " .:-=+*#%@"
    rgb_list = rgb_buf.tolist()
    mask_list = mask_buf.tolist()

    for r_idx in range(rows_chars):
        y_top = r_idx * 2
        y_bot = y_top + 1
        top_row = rgb_list[y_top]
        bot_row = rgb_list[y_bot]
        if unicode_mode:
            run_key: Optional[Tuple[int, int, int, int, int, int]] = None
            run_len = 0
            for c_idx in range(width_cols):
                tr, tg, tb = top_row[c_idx]
                br, bg, bb = bot_row[c_idx]
                qk = (tr & 0xFC, tg & 0xFC, tb & 0xFC, br & 0xFC, bg & 0xFC, bb & 0xFC)
                if qk == run_key:
                    run_len += 1
                else:
                    if run_len > 0 and run_key is not None:
                        out.append("\u2580" * run_len, style=_get_halfblock_style(*run_key))
                    run_key = qk
                    run_len = 1
            if run_len > 0 and run_key is not None:
                out.append("\u2580" * run_len, style=_get_halfblock_style(*run_key))
        else:
            m_top = mask_list[y_top]
            m_bot = mask_list[y_bot]
            run_chars: List[str] = []
            run_style = ""
            for c_idx in range(width_cols):
                if not (m_top[c_idx] or m_bot[c_idx]):
                    ch, st = " ", ""
                else:
                    tr, tg, tb = top_row[c_idx]
                    br, bg, bb = bot_row[c_idx]
                    lum = 0.5 * ((0.30 * tr + 0.59 * tg + 0.11 * tb) + (0.30 * br + 0.59 * bg + 0.11 * bb))
                    ch = ascii_ramp[max(1, min(len(ascii_ramp) - 1, int(lum / 255.0 * (len(ascii_ramp) - 1))))]
                    st = "bold cyan" if lum > 170 else "white"
                if st == run_style:
                    run_chars.append(ch)
                else:
                    if run_chars:
                        out.append("".join(run_chars), style=run_style)
                    run_chars = [ch]
                    run_style = st
            if run_chars:
                out.append("".join(run_chars), style=run_style)

        out.append("  ")
        if r_idx < len(digits):
            lbl, deg = digits[r_idx]
            filled = int(round((deg / 180.0) * 6))
            b_char = "\u2588" if unicode_mode else "#"
            e_char = "\u2591" if unicode_mode else "-"
            bar = (b_char * filled) + (e_char * (6 - filled))
            col = "bold red" if "HALT" in state_label.upper() else ("cyan" if deg >= 60 else "green")
            out.append(f"{lbl}:{deg:3d}", style="bold white")
            out.append(f"{'°' if unicode_mode else 'd'} ", style="dim white")
            out.append(bar, style=col)
        else:
            note_idx = r_idx - len(digits)
            if note_idx < len(mat_notes):
                out.append(mat_notes[note_idx], style="dim cyan" if note_idx < 3 else "dim white")
        if r_idx < rows_chars - 1:
            out.append("\n")

    return out


# ---------------------------------------------------------------------------
# Subprocess Bridge + Interactive Tkinter 3D Companion Window
# ---------------------------------------------------------------------------

class Hand3DBridge:
    """
    Launches and feeds the interactive Tkinter 3D Prosthetic Hand Viewer
    (`hand_3d_viewer.py`) as an isolated child process over stdin JSON lines.
    """

    def __init__(self, enabled: bool = True, stage_name: str = "Prosthetic Glove 3D", upright: bool = False) -> None:
        self.enabled = False
        self.status_msg = "OFF (--no-3d)"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._last_payload: Optional[Dict[str, Any]] = None
        self._last_send_t: float = 0.0
        if not enabled:
            return
        try:
            script_path = str(Path(__file__).resolve())
            cmd = [sys.executable, script_path, "--pipe", "--title", stage_name]
            if upright:
                cmd.append("--upright")
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self.enabled = True
            self.status_msg = "3D WINDOW ACTIVE (Drag to Orbit)"
        except Exception as exc:
            self.status_msg = f"3D UNAVAILABLE ({type(exc).__name__})"
            self._proc = None

    def update(
        self,
        servos: Sequence[float],
        state: str,
        rule: str = "",
        p_eeg: float = 0.0,
        p_voice: float = 0.0,
        latency_ms: float = 0.0,
        estop: bool = False,
        target_object: str = "NONE",
        object_contact: bool = False,
        grip_force_n: float = 0.0,
        pth_sensor: str = "",
        sensory_phase: str = "",
        grip_progress: float = 1.0,
        finger_forces: Sequence[float] = (),
    ) -> None:
        if not self.enabled or self._proc is None:
            return
        if self._proc.poll() is not None:
            self.enabled = False
            self.status_msg = "3D WINDOW CLOSED"
            return
        if self._proc.stdin is None:
            return
        payload = {
            "servos": [round(float(a), 1) for a in servos],
            "state": state,
            "rule": rule,
            "p_eeg": round(float(p_eeg), 3),
            "p_voice": round(float(p_voice), 3),
            "latency": round(float(latency_ms), 1),
            "estop": bool(estop),
            "target_object": str(target_object),
            "object_contact": bool(object_contact),
            "grip_force_n": round(float(grip_force_n), 2),
            "pth_sensor": str(pth_sensor),
            "sensory_phase": str(sensory_phase),
            "grip_progress": round(float(grip_progress), 3),
            "finger_forces": [round(float(f), 2) for f in finger_forces] if finger_forces else [],
        }
        now_s = time.monotonic()
        if self._last_payload == payload and (now_s - self._last_send_t) < 0.25:
            return
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            self._last_payload = payload
            self._last_send_t = now_s
        except Exception:
            self.enabled = False
            self.status_msg = "3D PIPE CLOSED"

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    try:
                        self._proc.stdin.write('{"_eof": true}\n')
                        self._proc.stdin.flush()
                    except Exception:
                        pass
                    try:
                        self._proc.stdin.close()
                    except Exception:
                        pass
                try:
                    self._proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=1.0)
                    except Exception:
                        pass
            except Exception:
                pass
            self._proc = None
        self.enabled = False


def run_tk_3d_viewer(
    demo: bool = False,
    pipe: bool = False,
    title: str = "3D Prosthetic Glove Twin",
    upright: bool = False,
) -> int:
    """Launch the interactive 3D articulated glove viewport in Tkinter with spring physics & holo FX."""
    import queue
    import random
    import threading
    import tkinter as tk

    pal_init = STYLE_PRESETS[STYLE_NAMES[0]]
    root = tk.Tk()
    root.title(f"FYP Prosthetic Glove — {title}")
    root.geometry("860x710")
    root.configure(bg=pal_init["bg_hex"])

    init_servos = [24.0, 26.0, 32.0, 40.0, 46.0] if demo else [12.0, 12.0, 12.0, 12.0, 12.0]
    state: Dict[str, Any] = {
        "servos_target": list(init_servos),
        "servos_smooth": list(init_servos),
        "servo_vel": [0.0, 0.0, 0.0, 0.0, 0.0],
        "wrist_cur": [0.0, 0.0, 0.0, 0.0],
        "state": "STUDIO REST" if demo else "REST",
        "prev_state": "STUDIO REST" if demo else "REST",
        "rule": "PASSIVE_EQUILIBRIUM",
        "p_eeg": 0.0,
        "p_voice": 0.0,
        "latency": 0.0,
        "estop": False,
        "target_object": "NONE",
        "object_contact": False,
        "prev_contact": False,
        "grip_force_n": 0.0,
        "grip_progress": 1.0,
        "finger_forces": [0.0, 0.0, 0.0, 0.0, 0.0],
        "pth_sensor": "",
        "sensory_phase": "",
        "azim": 34.0 if upright else 214.0,
        "elev": 16.0 if upright else -14.0,
        "roll": 0.0 if upright else 148.0,
        "azim_vel": 0.0,
        "elev_vel": 0.0,
        "cam_target": None,
        "zoom": 1.0,
        "auto_orbit": False,
        "style_idx": 0,
        "demo_idx": 0,
        "last_drag": None,
        "shockwaves": [],
        "particles": [],
        "tip_trails": [[] for _ in range(5)],
    }

    q_in: "queue.Queue[dict]" = queue.Queue()

    if pipe:
        def _stdin_reader() -> None:
            try:
                for line in sys.stdin:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        q_in.put(json.loads(s))
                    except Exception:
                        pass
            except Exception:
                pass
            q_in.put({"_eof": True})

        threading.Thread(target=_stdin_reader, daemon=True).start()

    # Header HUD
    hdr = tk.Frame(root, bg="#0f172a", height=48)
    hdr.pack(fill="x", side="top")
    lbl_title = tk.Label(
        hdr,
        text="3D MECHA PROSTHETIC TWIN  |  Ceramic Armor + Cyan PCB Core + Copper Servos + Flex Bellows",
        fg="#38bdf8",
        bg="#0f172a",
        font=("Consolas", 10, "bold"),
    )
    lbl_title.pack(side="left", padx=12, pady=8)
    lbl_badge = tk.Label(
        hdr,
        text=f" {state['state']} ",
        fg="#0f172a",
        bg="#38bdf8",
        font=("Consolas", 10, "bold"),
        padx=8,
        pady=2,
    )
    lbl_badge.pack(side="right", padx=12, pady=8)

    canvas = tk.Canvas(root, bg=pal_init["bg_hex"], highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    # Bottom Control + Material Telemetry Bar
    bar = tk.Frame(root, bg="#0f172a")
    bar.pack(fill="x", side="bottom")

    ctrl_row = tk.Frame(bar, bg="#0f172a")
    ctrl_row.pack(fill="x", padx=8, pady=(6, 2))

    btn_refs: Dict[str, tk.Button] = {}

    def _set_view(az: float, el: float, roll: float = 0.0) -> None:
        state["cam_target"] = (az % 360.0, el, roll % 360.0)
        state["azim_vel"] = 0.0
        state["elev_vel"] = 0.0
        state["auto_orbit"] = False

    def _toggle_orbit() -> None:
        state["auto_orbit"] = not state["auto_orbit"]
        state["cam_target"] = None

    def _cycle_style() -> None:
        state["style_idx"] = (state["style_idx"] + 1) % len(STYLE_NAMES)
        style_nm = STYLE_NAMES[state["style_idx"]]
        if "style" in btn_refs:
            btn_refs["style"].configure(text=f"Style: {style_nm}")

    for btn_key, btn_txt, cmd_fn in (
        ("grasp", "Object Grasp", lambda: _set_view(34.0, 16.0, 0.0)),
        ("studio", "Studio Photo", lambda: _set_view(214.0, -14.0, 148.0)),
        ("dorsal", "Upright Dorsal", lambda: _set_view(-142.0, 15.0, 0.0)),
        ("iso", "Isometric Palm", lambda: _set_view(24.0, 15.0, 0.0)),
        ("palm", "Palmar Front", lambda: _set_view(0.0, 6.0, 0.0)),
        ("thumb", "Radial Thumb", lambda: _set_view(72.0, 14.0, 0.0)),
        ("orbit", "Auto Orbit", _toggle_orbit),
        ("style", f"Style: {STYLE_NAMES[0]}", _cycle_style),
    ):
        btn = tk.Button(
            ctrl_row,
            text=btn_txt,
            command=cmd_fn,
            bg="#1e293b",
            fg="#e2e8f0",
            activebackground="#334155",
            activeforeground="#38bdf8",
            relief="flat",
            font=("Consolas", 8, "bold"),
            padx=7,
            pady=3,
        )
        btn.pack(side="left", padx=3)
        btn_refs[btn_key] = btn

    demo_poses = [
        ("STUDIO REST", [24, 26, 32, 40, 46]),
        ("GRASP (Power)", [110, 145, 150, 150, 145]),
        ("PINCH (Thumb+Idx)", [100, 118, 18, 14, 10]),
        ("UP (Point Up)", [85, 0, 140, 145, 145]),
        ("DOWN (Flex Down)", [45, 95, 98, 100, 102]),
        ("LEFT (Yaw Left)", [95, 30, 130, 140, 145]),
        ("RIGHT (Yaw Right)", [20, 125, 135, 140, 35]),
        ("GO / RELEASE", [0, 0, 0, 0, 0]),
        ("STOP / HALT", [22, 22, 22, 22, 22]),
    ]

    if demo:
        def _next_demo_pose() -> None:
            state["demo_idx"] = (state["demo_idx"] + 1) % len(demo_poses)
            nm, angs = demo_poses[state["demo_idx"]]
            state["servos_target"] = list(angs)
            state["state"] = nm
            state["rule"] = "DEMO_CYCLE"
            state["estop"] = "STOP" in nm

        tk.Button(
            ctrl_row,
            text="Next Pose",
            command=_next_demo_pose,
            bg="#0e7490",
            fg="#ffffff",
            relief="flat",
            font=("Consolas", 8, "bold"),
            padx=8,
            pady=3,
        ).pack(side="right", padx=3)

    lbl_stats = tk.Label(
        bar,
        text="D3:12°  D5:12°  D6:12°  D9:12°  D10:12°  |  Drag Mouse: 360° Orbit + Inertia  |  Wheel: Zoom",
        fg="#cbd5e1",
        bg="#0f172a",
        font=("Consolas", 9),
        anchor="w",
    )
    lbl_stats.pack(fill="x", padx=12, pady=(2, 8))

    def _on_press(ev: tk.Event) -> None:
        state["last_drag"] = (ev.x, ev.y)
        state["auto_orbit"] = False
        state["cam_target"] = None
        state["azim_vel"] = 0.0
        state["elev_vel"] = 0.0

    def _on_drag(ev: tk.Event) -> None:
        last = state["last_drag"]
        if last is not None:
            dx = ev.x - last[0]
            dy = ev.y - last[1]
            d_az = dx * 0.55
            d_el = dy * 0.45
            state["azim"] = (state["azim"] + d_az) % 360.0
            state["elev"] = max(-75.0, min(75.0, state["elev"] + d_el))
            state["azim_vel"] = max(-6.0, min(6.0, d_az * 0.75))
            state["elev_vel"] = max(-4.0, min(4.0, d_el * 0.75))
        state["last_drag"] = (ev.x, ev.y)

    def _on_release(_: tk.Event) -> None:
        state["last_drag"] = None

    def _on_wheel(ev: tk.Event) -> None:
        step = 1.10 if ev.delta > 0 else 0.91
        state["zoom"] = max(0.55, min(2.2, state["zoom"] * step))

    canvas.bind("<ButtonPress-1>", _on_press)
    canvas.bind("<B1-Motion>", _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)
    canvas.bind("<MouseWheel>", _on_wheel)

    model = ProstheticHand3DModel()
    last_demo_switch = time.monotonic()
    last_tick_t = last_demo_switch
    last_bg_hex = ""
    fps_smooth = 60.0

    # Persistent Z-layered canvas anchors & object pools (zero delete("all") per frame)
    anc_bg = canvas.create_line(0, 0, 0, 0, state="hidden")
    halo_ids = [canvas.create_oval(0, 0, 0, 0, fill=pal_init["bg_hex"], outline="") for _ in range(3)]
    spoke_ids = [canvas.create_line(0, 0, 0, 0, width=1, state="hidden") for _ in range(6)]
    arc_ids = [canvas.create_line(0, 0, 0, 0, width=2 if i < 6 else 1, state="hidden") for i in range(14)]
    oct_id = canvas.create_line(0, 0, 0, 0, width=1, state="hidden")
    sw_ids = [canvas.create_line(0, 0, 0, 0, width=2, state="hidden") for _ in range(4)]

    anc_hand = canvas.create_line(0, 0, 0, 0, state="hidden")
    poly_pool: List[int] = []
    poly_fill_cache: List[str] = []
    poly_vis_count = 0

    anc_fx = canvas.create_line(0, 0, 0, 0, state="hidden")
    trail_pool = [canvas.create_line(0, 0, 0, 0, width=1, state="hidden") for _ in range(30)]
    trail_vis_count = 0
    tendon_glow_pool = [canvas.create_line(0, 0, 0, 0, width=3, state="hidden") for _ in range(25)]
    tendon_core_pool = [canvas.create_line(0, 0, 0, 0, width=1, state="hidden") for _ in range(25)]
    tendon_vis_count = 0
    tdot_outer = [canvas.create_oval(0, 0, 0, 0, outline="", state="hidden") for _ in range(5)]
    tdot_inner = [canvas.create_oval(0, 0, 0, 0, fill="#ffffff", outline="", state="hidden") for _ in range(5)]
    fsr_outer = [canvas.create_oval(0, 0, 0, 0, outline="#4ade80", width=2, state="hidden") for _ in range(5)]
    fsr_inner = [canvas.create_oval(0, 0, 0, 0, fill="#bbf7d0", outline="", state="hidden") for _ in range(5)]
    particle_pool = [canvas.create_oval(0, 0, 0, 0, outline="", state="hidden") for _ in range(38)]
    particle_vis_count = 0

    anc_hud = canvas.create_line(0, 0, 0, 0, state="hidden")
    callout_ids = [
        canvas.create_text(
            14,
            16 + ci * 16,
            text="",
            anchor="nw",
            fill="#94a3b8",
            font=("Consolas", 8, "bold" if ci == 0 else "normal"),
        )
        for ci in range(7)
    ]
    hud_act_title = canvas.create_text(
        0, 16, text="ACTUATOR TELEMETRY", anchor="nw", fill="#38bdf8", font=("Consolas", 8, "bold")
    )
    pin_labels = ("D3 TH", "D5 IX", "D6 MD", "D9 RG", "D10 PK")
    hud_pins = [
        canvas.create_text(0, 34 + i * 15, text=p_lbl, anchor="nw", fill="#cbd5e1", font=("Consolas", 8))
        for i, p_lbl in enumerate(pin_labels)
    ]
    hud_bgs = [
        canvas.create_rectangle(0, 37 + i * 15, 0, 44 + i * 15, fill="#111c33", outline="#1e293b")
        for i in range(5)
    ]
    hud_fgs = [
        canvas.create_rectangle(0, 37 + i * 15, 0, 44 + i * 15, fill="#38bdf8", outline="", state="hidden")
        for i in range(5)
    ]
    hud_degs = [
        canvas.create_text(0, 34 + i * 15, text="  0°", anchor="nw", fill="#94a3b8", font=("Consolas", 8))
        for i in range(5)
    ]

    last_hud_sig: Optional[Tuple[Any, ...]] = None
    last_orbit_state: Optional[bool] = None
    last_badge_sig: Optional[Tuple[str, str]] = None
    last_stats_sig: Optional[Tuple[Any, ...]] = None
    last_stats_fps_t: float = 0.0
    _sw_ang = np.linspace(0.0, 2.0 * math.pi, 26, endpoint=True)
    _floor_oct_a = np.linspace(0.0, 2.0 * math.pi, 13, endpoint=True)
    _arc_ts_unit = np.linspace(0.0, 1.0, 5)
    _arc_specs = ((34.0, 1.35, 6, 0.68), (46.0, -0.95, 8, 0.48))

    def _spawn_transition_fx(accent_rgb: Tuple[int, int, int]) -> None:
        state["shockwaves"].append({"r": 16.0, "alpha": 1.0, "rgb": accent_rgb})
        if len(state["shockwaves"]) > 4:
            state["shockwaves"].pop(0)
        for _ in range(14):
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(10.0, 28.0)
            life = random.uniform(0.55, 1.05)
            state["particles"].append(
                [
                    math.cos(ang) * rad,
                    random.uniform(-22.0, 22.0),
                    math.sin(ang) * rad,
                    math.cos(ang) * random.uniform(10.0, 26.0),
                    random.uniform(22.0, 48.0),
                    math.sin(ang) * random.uniform(10.0, 26.0),
                    life,
                    life,
                    accent_rgb,
                ]
            )
        if len(state["particles"]) > 38:
            state["particles"] = state["particles"][-38:]

    def _draw_holo_stage(
        rot: np.ndarray,
        t_now: float,
        accent: Tuple[int, int, int],
        bg_rgb: Tuple[int, int, int],
        w: int,
        h: int,
        cam_dist: float,
        cx: float,
        cy: float,
        scale: float,
        dt: float,
        y_shift: float,
    ) -> None:
        halo_y = cy - h * 0.02
        base_rad = min(w, h) * 0.38
        for idx_h, (mult, t_mix) in enumerate(((1.0, 0.08), (0.68, 0.13), (0.40, 0.17))):
            rad_x = base_rad * mult
            rad_y = rad_x * 0.92
            halo_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, t_mix))
            canvas.coords(halo_ids[idx_h], cx - rad_x, halo_y - rad_y, cx + rad_x, halo_y + rad_y)
            canvas.itemconfigure(halo_ids[idx_h], fill=halo_col)

        is_upright = abs(((state["roll"] + 180.0) % 360.0) - 180.0) < 25.0
        if is_upright:
            floor_y = -68.0
            spoke_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, 0.22))
            ring_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, 0.30))

            sp_angs = np.arange(6, dtype=np.float32) * (math.pi / 6.0) + np.float32(t_now * 0.12)
            cs_s = np.cos(sp_angs) * 62.0
            sn_s = np.sin(sp_angs) * 62.0
            spokes = np.empty((12, 3), dtype=np.float32)
            spokes[0::2, 0], spokes[0::2, 1], spokes[0::2, 2] = -cs_s, floor_y, -sn_s
            spokes[1::2, 0], spokes[1::2, 1], spokes[1::2, 2] = cs_s, floor_y, sn_s
            sp2d, _ = model.project_points(spokes, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
            sp_list = sp2d.tolist()
            for idx_s in range(6):
                x0_s, y0_s = sp_list[2 * idx_s]
                x1_s, y1_s = sp_list[2 * idx_s + 1]
                canvas.coords(spoke_ids[idx_s], x0_s, y0_s, x1_s, y1_s)
                canvas.itemconfigure(spoke_ids[idx_s], fill=spoke_col, state="normal")

            arc_slot = 0
            for ring_r, spin_spd, n_seg, mix_t in _arc_specs:
                arc_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, mix_t))
                arc_span = (2.0 * math.pi / n_seg) * 0.62
                base_a = t_now * spin_spd
                all_a = base_a + (np.arange(n_seg, dtype=np.float32)[:, None] * (2.0 * math.pi / n_seg)) + (_arc_ts_unit[None, :] * arc_span)
                pts_arc = np.stack(
                    [np.cos(all_a) * ring_r, np.full_like(all_a, -66.0), np.sin(all_a) * ring_r], axis=2
                ).reshape(-1, 3).astype(np.float32)
                p2d, _ = model.project_points(pts_arc, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
                p2d_segs = p2d.reshape(n_seg, 10).tolist()
                for seg_i in range(n_seg):
                    aid = arc_ids[arc_slot]
                    canvas.coords(aid, *p2d_segs[seg_i])
                    canvas.itemconfigure(aid, fill=arc_col, state="normal")
                    arc_slot += 1

            oct_a = _floor_oct_a + t_now * 0.12
            oct_pts = np.stack(
                [np.cos(oct_a) * 60.0, np.full_like(oct_a, floor_y), np.sin(oct_a) * 60.0], axis=1
            ).astype(np.float32)
            o2d, _ = model.project_points(oct_pts, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
            canvas.coords(oct_id, *o2d.ravel().tolist())
            canvas.itemconfigure(oct_id, fill=ring_col, state="normal")
        else:
            for sid in spoke_ids:
                canvas.itemconfigure(sid, state="hidden")
            for aid in arc_ids:
                canvas.itemconfigure(aid, state="hidden")
            canvas.itemconfigure(oct_id, state="hidden")

        alive_sw = []
        sw_i = 0
        for sw in state["shockwaves"]:
            sw["r"] += dt * 78.0
            sw["alpha"] -= dt * 1.45
            if sw["alpha"] > 0.05 and sw_i < 4:
                alive_sw.append(sw)
                sw_pts = np.stack(
                    [np.cos(_sw_ang) * sw["r"], np.full_like(_sw_ang, -18.0 + (1.0 - sw["alpha"]) * 24.0), np.sin(_sw_ang) * sw["r"]],
                    axis=1,
                ).astype(np.float32)
                sw2d, _ = model.project_points(sw_pts, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
                sw_col = _rgb_to_hex(_blend_rgb(bg_rgb, sw["rgb"], sw["alpha"] * 0.85))
                canvas.coords(sw_ids[sw_i], *sw2d.ravel().tolist())
                canvas.itemconfigure(sw_ids[sw_i], fill=sw_col, state="normal")
                sw_i += 1
        for k_h in range(sw_i, 4):
            canvas.itemconfigure(sw_ids[k_h], state="hidden")
        state["shockwaves"] = alive_sw

    def _draw_tendons_and_trails(
        rot: np.ndarray,
        tendons: Sequence[Tuple[np.ndarray, float]],
        t_now: float,
        accent: Tuple[int, int, int],
        pal: Dict[str, Any],
        cam_dist: float,
        cx: float,
        cy: float,
        scale: float,
        y_shift: float,
    ) -> None:
        nonlocal trail_vis_count, tendon_vis_count
        bg_rgb = pal["bg_rgb"]
        trails: List[List[np.ndarray]] = state["tip_trails"]
        acc_hex_dot = _rgb_to_hex(accent)
        tr_slot = 0
        td_slot = 0

        for t_idx, (pts3d, deg) in enumerate(tendons):
            tip_world = pts3d[-1].copy()
            trail = trails[t_idx]
            trail.append(tip_world)
            if len(trail) > 7:
                trail.pop(0)

            if len(trail) >= 3 and float(np.linalg.norm(trail[-1] - trail[0])) > 1.8:
                tr2d, _ = model.project_points(
                    np.stack(trail, axis=0), rot, cam_dist, cx, cy, scale, y_shift=y_shift
                )
                tr_pts = tr2d.tolist()
                for k in range(len(tr_pts) - 1):
                    if tr_slot >= len(trail_pool):
                        lid = canvas.create_line(0, 0, 0, 0, state="hidden")
                        canvas.tag_lower(lid, anc_hud)
                        trail_pool.append(lid)
                    frac = (k + 1) / len(tr_pts)
                    tr_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, frac * 0.75))
                    lid = trail_pool[tr_slot]
                    canvas.coords(lid, tr_pts[k][0], tr_pts[k][1], tr_pts[k + 1][0], tr_pts[k + 1][1])
                    canvas.itemconfigure(lid, fill=tr_col, width=max(1, int(round(frac * 3))), state="normal")
                    tr_slot += 1

            t2d, tz = model.project_points(pts3d, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
            active = deg >= 65.0
            glow_line_col = _rgb_to_hex(_blend_rgb(bg_rgb, accent, 0.42 if active else 0.22))
            core_col = _rgb_to_hex(pal["tendon_active"] if active else pal["tendon_idle"])
            t_pts_list = t2d.tolist()

            for k in range(len(t_pts_list) - 1):
                if 0.5 * float(tz[k] + tz[k + 1]) <= 1.5:
                    continue
                if td_slot >= len(tendon_glow_pool):
                    gl_id = canvas.create_line(0, 0, 0, 0, state="hidden")
                    co_id = canvas.create_line(0, 0, 0, 0, state="hidden")
                    canvas.tag_lower(gl_id, anc_hud)
                    canvas.tag_lower(co_id, anc_hud)
                    tendon_glow_pool.append(gl_id)
                    tendon_core_pool.append(co_id)
                x0_t, y0_t = t_pts_list[k]
                x1_t, y1_t = t_pts_list[k + 1]
                gl_id = tendon_glow_pool[td_slot]
                co_id = tendon_core_pool[td_slot]
                canvas.coords(gl_id, x0_t, y0_t, x1_t, y1_t)
                canvas.itemconfigure(gl_id, fill=glow_line_col, width=5 if active else 3, state="normal")
                canvas.coords(co_id, x0_t, y0_t, x1_t, y1_t)
                canvas.itemconfigure(co_id, fill=core_col, width=2 if active else 1, state="normal")
                td_slot += 1

            u = (t_now * (1.45 if active else 0.65) + t_idx * 0.21) % 1.0
            seg_f = u * max(1, len(t2d) - 1)
            seg_i = min(len(t2d) - 2, int(seg_f))
            alpha_s = seg_f - seg_i
            z_dot = float(tz[seg_i] + (tz[seg_i + 1] - tz[seg_i]) * alpha_s)
            if z_dot > 1.5 and t_idx < 5:
                px_p = float(t2d[seg_i, 0] + (t2d[seg_i + 1, 0] - t2d[seg_i, 0]) * alpha_s)
                py_p = float(t2d[seg_i, 1] + (t2d[seg_i + 1, 1] - t2d[seg_i, 1]) * alpha_s)
                r_outer = 4.2 if active else 3.0
                r_inner = 1.8 if active else 1.2
                canvas.coords(tdot_outer[t_idx], px_p - r_outer, py_p - r_outer, px_p + r_outer, py_p + r_outer)
                canvas.itemconfigure(tdot_outer[t_idx], fill=acc_hex_dot, state="normal")
                canvas.coords(tdot_inner[t_idx], px_p - r_inner, py_p - r_inner, px_p + r_inner, py_p + r_inner)
                canvas.itemconfigure(tdot_inner[t_idx], state="normal")
            elif t_idx < 5:
                canvas.itemconfigure(tdot_outer[t_idx], state="hidden")
                canvas.itemconfigure(tdot_inner[t_idx], state="hidden")

        for k_h in range(tr_slot, trail_vis_count):
            canvas.itemconfigure(trail_pool[k_h], state="hidden")
        trail_vis_count = tr_slot
        for k_h in range(td_slot, tendon_vis_count):
            canvas.itemconfigure(tendon_glow_pool[k_h], state="hidden")
            canvas.itemconfigure(tendon_core_pool[k_h], state="hidden")
        tendon_vis_count = td_slot

    def _draw_particles(
        rot: np.ndarray,
        bg_rgb: Tuple[int, int, int],
        cam_dist: float,
        cx: float,
        cy: float,
        scale: float,
        dt: float,
        y_shift: float,
    ) -> None:
        nonlocal particle_vis_count
        alive_p = []
        pts_list: List[List[float]] = []
        for p in state["particles"]:
            p[0] += p[3] * dt
            p[1] += p[4] * dt
            p[2] += p[5] * dt
            p[6] -= dt
            if p[6] > 0.0:
                alive_p.append(p)
                pts_list.append([p[0], p[1], p[2]])
        state["particles"] = alive_p
        n_alive = len(pts_list)
        if n_alive > 0:
            p2d, _ = model.project_points(
                np.array(pts_list, dtype=np.float32), rot, cam_dist, cx, cy, scale, y_shift=y_shift
            )
            p2d_l = p2d.tolist()
            for idx_p in range(min(n_alive, len(particle_pool))):
                p = alive_p[idx_p]
                frac = max(0.0, min(1.0, p[6] / p[7]))
                px_i, py_i = p2d_l[idx_p]
                rad = 1.2 + 2.2 * frac
                p_col = _rgb_to_hex(_blend_rgb(bg_rgb, p[8], frac))
                oid = particle_pool[idx_p]
                canvas.coords(oid, px_i - rad, py_i - rad, px_i + rad, py_i + rad)
                canvas.itemconfigure(oid, fill=p_col, state="normal")
        vis_now = min(n_alive, len(particle_pool))
        for k_h in range(vis_now, particle_vis_count):
            canvas.itemconfigure(particle_pool[k_h], state="hidden")
        particle_vis_count = vis_now

    def _draw_hud_overlay(
        w: int,
        acc_hex: str,
        style_name: str,
        s_ang: Sequence[int],
    ) -> None:
        nonlocal last_hud_sig
        obj_lbl = state.get("target_object", "NONE")
        pth_lbl = state.get("pth_sensor", "PTH-BASE")
        f_val = round(float(state.get("grip_force_n", 0.0)), 1)
        ph_lbl = state.get("sensory_phase", "IDLE")
        hud_sig = (w, acc_hex, style_name, tuple(s_ang), obj_lbl, pth_lbl, f_val, ph_lbl)
        if hud_sig == last_hud_sig:
            return
        last_hud_sig = hud_sig

        callout_lines = [
            f"CYBERNETIC STACK  [{style_name.upper()}]",
            "• Dorsal : Matte Ceramic Armor Plates",
            "• Core   : Gunmetal + Cyan PCB Array",
            "• Actuat.: Copper Servos + Flex Bellows",
            "• Grips  : Ribbed Palmar + Side LEDs",
        ]
        if obj_lbl not in ("NONE", "", "IDLE") or pth_lbl:
            callout_lines.append(f"• Object : {obj_lbl} ({ph_lbl})")
            callout_lines.append(f"• Sensor : {pth_lbl or 'PTH-BASE'} | {f_val:.1f} N")
        for ci, cid in enumerate(callout_ids):
            if ci < len(callout_lines):
                canvas.itemconfigure(cid, text=callout_lines[ci], fill=acc_hex if ci == 0 else "#94a3b8", state="normal")
            else:
                canvas.itemconfigure(cid, state="hidden")

        x0 = w - 164
        canvas.coords(hud_act_title, x0, 16)
        canvas.itemconfigure(hud_act_title, fill=acc_hex)
        for idx_b, deg_v in enumerate(s_ang):
            yb = 34 + idx_b * 15
            bx0, bx1 = x0 + 48, x0 + 116
            canvas.coords(hud_pins[idx_b], x0, yb)
            canvas.coords(hud_bgs[idx_b], bx0, yb + 3, bx1, yb + 10)
            fill_w = int(round((deg_v / 180.0) * (bx1 - bx0)))
            if fill_w > 0:
                b_col = acc_hex if deg_v >= 55 else "#38bdf8"
                canvas.coords(hud_fgs[idx_b], bx0, yb + 3, bx0 + fill_w, yb + 10)
                canvas.itemconfigure(hud_fgs[idx_b], fill=b_col, state="normal")
            else:
                canvas.itemconfigure(hud_fgs[idx_b], state="hidden")
            canvas.coords(hud_degs[idx_b], bx1 + 6, yb)
            canvas.itemconfigure(hud_degs[idx_b], text=f"{deg_v:3d}°")

    def _tick() -> None:
        nonlocal last_demo_switch, last_tick_t, last_bg_hex, fps_smooth
        nonlocal poly_vis_count, last_orbit_state, last_badge_sig, last_stats_sig, last_stats_fps_t
        now = time.monotonic()
        raw_dt = now - last_tick_t
        dt = max(0.004, min(0.040, raw_dt))
        if raw_dt > 1e-4:
            fps_smooth = fps_smooth * 0.85 + min(120.0, 1.0 / raw_dt) * 0.15
        last_tick_t = now

        # Drain queued updates from Command Prompt sim
        while True:
            try:
                msg = q_in.get_nowait()
            except queue.Empty:
                break
            if msg.get("_eof"):
                root.destroy()
                return
            if "servos" in msg:
                state["servos_target"] = list(msg["servos"])
            state["state"] = str(msg.get("state", state["state"]))
            state["rule"] = str(msg.get("rule", state["rule"]))
            state["p_eeg"] = float(msg.get("p_eeg", state["p_eeg"]))
            state["p_voice"] = float(msg.get("p_voice", state["p_voice"]))
            state["latency"] = float(msg.get("latency", state["latency"]))
            state["estop"] = bool(msg.get("estop", state["estop"]))
            state["target_object"] = str(msg.get("target_object", state["target_object"]))
            state["object_contact"] = bool(msg.get("object_contact", state["object_contact"]))
            state["grip_force_n"] = float(msg.get("grip_force_n", state["grip_force_n"]))
            state["pth_sensor"] = str(msg.get("pth_sensor", state["pth_sensor"]))
            state["sensory_phase"] = str(msg.get("sensory_phase", state["sensory_phase"]))
            state["grip_progress"] = float(msg.get("grip_progress", state["grip_progress"]))
            if "finger_forces" in msg and msg["finger_forces"]:
                state["finger_forces"] = list(msg["finger_forces"])

        if demo and (now - last_demo_switch) > 2.8:
            state["demo_idx"] = (state["demo_idx"] + 1) % len(demo_poses)
            nm, angs = demo_poses[state["demo_idx"]]
            state["servos_target"] = list(angs)
            state["state"] = nm
            state["rule"] = "STANDALONE_3D_DEMO"
            state["estop"] = "STOP" in nm
            last_demo_switch = now

        style_name = STYLE_NAMES[state["style_idx"]]
        pal = STYLE_PRESETS[style_name]
        accent = _resolve_state_accent(state["state"], style_name)
        acc_hex = _rgb_to_hex(accent)
        bg_hex = pal["bg_hex"]
        if bg_hex != last_bg_hex:
            canvas.configure(bg=bg_hex)
            root.configure(bg=bg_hex)
            last_bg_hex = bg_hex

        if state["state"] != state["prev_state"]:
            _spawn_transition_fx(accent)
            state["prev_state"] = state["state"]
        if bool(state["object_contact"]) and not bool(state["prev_contact"]):
            _spawn_transition_fx((68, 248, 198))
        state["prev_contact"] = bool(state["object_contact"])

        # Camera smooth preset glide, auto-orbit, or inertial mouse momentum
        if state["cam_target"] is not None:
            taz, tel, troll = state["cam_target"]
            d_az = ((taz - state["azim"] + 180.0) % 360.0) - 180.0
            d_el = tel - state["elev"]
            d_rl = ((troll - state["roll"] + 180.0) % 360.0) - 180.0
            alpha_c = min(1.0, dt * 10.0)
            state["azim"] = (state["azim"] + d_az * alpha_c) % 360.0
            state["elev"] += d_el * alpha_c
            state["roll"] = (state["roll"] + d_rl * alpha_c) % 360.0
            if abs(d_az) < 0.35 and abs(d_el) < 0.35 and abs(d_rl) < 0.35:
                state["azim"], state["elev"], state["roll"] = taz, tel, troll
                state["cam_target"] = None
        elif state["auto_orbit"]:
            state["azim"] = (state["azim"] + 34.0 * dt) % 360.0
            d_rl = ((-state["roll"] + 180.0) % 360.0) - 180.0
            state["roll"] = (state["roll"] + d_rl * min(1.0, dt * 6.0)) % 360.0
        elif state["last_drag"] is None and (abs(state["azim_vel"]) > 0.02 or abs(state["elev_vel"]) > 0.02):
            state["azim"] = (state["azim"] + state["azim_vel"]) % 360.0
            state["elev"] = max(-75.0, min(75.0, state["elev"] + state["elev_vel"]))
            state["azim_vel"] *= 0.90
            state["elev_vel"] *= 0.90

        orb_now = bool(state["auto_orbit"])
        if orb_now != last_orbit_state and "orbit" in btn_refs:
            btn_refs["orbit"].configure(
                bg="#0e7490" if orb_now else "#1e293b",
                fg="#ffffff" if orb_now else "#e2e8f0",
            )
            last_orbit_state = orb_now

        # Second-order damped spring physics per digit (snappy 60 FPS articulation)
        k_springs = (220.0, 205.0, 190.0, 175.0, 162.0)
        damping = 26.0
        if state["estop"]:
            state["servo_vel"] = [0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            for i in range(5):
                x_cur = state["servos_smooth"][i]
                v_cur = state["servo_vel"][i]
                accel = k_springs[i] * (state["servos_target"][i] - x_cur) - damping * v_cur
                v_new = v_cur + accel * dt
                x_new = max(0.0, min(180.0, x_cur + v_new * dt))
                state["servos_smooth"][i] = x_new
                state["servo_vel"][i] = v_new

        render_servos = list(state["servos_smooth"])
        if not state["estop"]:
            for i in range(5):
                render_servos[i] = max(
                    0.0, min(180.0, render_servos[i] + 1.8 * math.sin(now * 2.2 - i * 0.45))
                )

        target_wrist, pulse_phase, _ = compute_gesture_pose(state["state"], now, state["estop"])
        w_alpha = min(1.0, dt * 11.0)
        for i in range(4):
            state["wrist_cur"][i] += (target_wrist[i] - state["wrist_cur"][i]) * w_alpha

        w = max(340, canvas.winfo_width())
        h = max(320, canvas.winfo_height())

        y_shift = 5.0
        scale = min(w / 138.0, h / 168.0) * state["zoom"]
        cx, cy = w * 0.50, h * 0.52
        cam_dist = 320.0

        rot = model.compute_camera_matrix(state["azim"], state["elev"], roll_deg=state["roll"])
        _draw_holo_stage(rot, now, accent, pal["bg_rgb"], w, h, cam_dist, cx, cy, scale, dt, y_shift)

        verts_all, rgb_all, cat_all, tendons, accent = model.build_scene_arrays(
            render_servos,
            state["state"],
            detail="high",
            style_name=style_name,
            wrist_pose=tuple(state["wrist_cur"]),  # type: ignore[arg-type]
            pulse_phase=pulse_phase,
            target_object=state.get("target_object", "NONE"),
            object_contact=bool(state.get("object_contact", False)),
            grip_progress=float(state.get("grip_progress", 1.0)),
            t_anim=now,
        )
        pts2d_sorted, rgb_lit_sorted, rot = model.project_arrays(
            verts_all,
            rgb_all,
            cat_all,
            azim_deg=state["azim"],
            elev_deg=state["elev"],
            cam_dist=cam_dist,
            cx=cx,
            cy=cy,
            scale=scale,
            y_shift=y_shift,
            accent=accent,
            pulse_phase=pulse_phase,
            style_name=style_name,
            roll_deg=state["roll"],
        )

        # Depth-sorted pooled 3D quads with cached fill/edge strings
        n_vis = len(pts2d_sorted)
        while len(poly_pool) < n_vis:
            pid = canvas.create_polygon(0, 0, 0, 0, 0, 0, 0, 0, fill="", outline="", width=1, state="hidden")
            canvas.tag_lower(pid, anc_fx)
            poly_pool.append(pid)
            poly_fill_cache.append("")

        pts_flat = pts2d_sorted.reshape(n_vis, 8).tolist()
        rgb_list = rgb_lit_sorted.tolist()
        coords_fn = canvas.coords
        cfg_fn = canvas.itemconfigure
        for idx_f in range(n_vis):
            pid = poly_pool[idx_f]
            coords_fn(pid, *pts_flat[idx_f])
            r, g, b = rgb_list[idx_f]
            # Quantize to 2-step RGB for high itemconfigure cache hit while invisible to eye
            rq, gq, bq = r & 0xFE, g & 0xFE, b & 0xFE
            hex_fill = f"#{rq:02x}{gq:02x}{bq:02x}"
            if poly_fill_cache[idx_f] != hex_fill or idx_f >= poly_vis_count:
                edge_hex = f"#{int(rq * 0.64 + 6.48):02x}{int(gq * 0.64 + 7.92):02x}{int(bq * 0.64 + 10.8):02x}"
                cfg_fn(pid, fill=hex_fill, outline=edge_hex, state="normal")
                poly_fill_cache[idx_f] = hex_fill
        for idx_h in range(n_vis, poly_vis_count):
            cfg_fn(poly_pool[idx_h], state="hidden")
        poly_vis_count = n_vis

        _draw_tendons_and_trails(rot, tendons, now, accent, pal, cam_dist, cx, cy, scale, y_shift)
        # Fingertip FSR tactile contact halos when grasping a physical object
        f_forces = state.get("finger_forces") or [0.0] * 5
        has_fsr = bool(state.get("object_contact")) and len(tendons) >= 5 and len(f_forces) >= 5
        if has_fsr:
            tip_pts = np.stack([tendons[idx_f][0][-1] for idx_f in range(5)], axis=0)
            tip2d, _ = model.project_points(tip_pts, rot, cam_dist, cx, cy, scale, y_shift=y_shift)
            t2d_l = tip2d.tolist()
            for idx_f in range(5):
                fv = float(f_forces[idx_f])
                if fv > 0.2:
                    tx_p, ty_p = t2d_l[idx_f]
                    rr = 5.0 + min(7.0, fv * 1.4) + 1.5 * pulse_phase
                    canvas.coords(fsr_outer[idx_f], tx_p - rr, ty_p - rr, tx_p + rr, ty_p + rr)
                    canvas.itemconfigure(fsr_outer[idx_f], state="normal")
                    canvas.coords(fsr_inner[idx_f], tx_p - 3.0, ty_p - 3.0, tx_p + 3.0, ty_p + 3.0)
                    canvas.itemconfigure(fsr_inner[idx_f], state="normal")
                else:
                    canvas.itemconfigure(fsr_outer[idx_f], state="hidden")
                    canvas.itemconfigure(fsr_inner[idx_f], state="hidden")
        else:
            for idx_f in range(5):
                canvas.itemconfigure(fsr_outer[idx_f], state="hidden")
                canvas.itemconfigure(fsr_inner[idx_f], state="hidden")

        _draw_particles(rot, pal["bg_rgb"], cam_dist, cx, cy, scale, dt, y_shift)

        s_ang = [int(round(a)) for a in state["servos_smooth"]]
        _draw_hud_overlay(w, acc_hex, style_name, s_ang)

        st_u = state["state"]
        badge_bg = (
            "#ef4444"
            if state["estop"] or "HALT" in st_u
            else ("#f59e0b" if "HOLD" in st_u or "ARTIFACT" in st_u else acc_hex)
        )
        badge_sig = (st_u, badge_bg)
        if badge_sig != last_badge_sig:
            lbl_badge.configure(text=f" {st_u} ", bg=badge_bg)
            last_badge_sig = badge_sig

        stats_sig = (tuple(s_ang), int(round(state["p_eeg"] * 100)), int(round(state["p_voice"] * 100)), int(round(state["latency"])))
        if stats_sig != last_stats_sig or (now - last_stats_fps_t) >= 0.15:
            lbl_stats.configure(
                text=(
                    f"D3 Thumb:{s_ang[0]:3d}°  D5 Index:{s_ang[1]:3d}°  D6 Middle:{s_ang[2]:3d}°  "
                    f"D9 Ring:{s_ang[3]:3d}°  D10 Pinky:{s_ang[4]:3d}°  |  "
                    f"EEG:{state['p_eeg']*100:4.0f}%  Voice:{state['p_voice']*100:4.0f}%  E2E:{state['latency']:4.0f}ms  "
                    f"|  FPS:{fps_smooth:4.0f}"
                )
            )
            last_stats_sig = stats_sig
            last_stats_fps_t = now
        frame_ms = (time.monotonic() - now) * 1000.0
        root.after(max(1, int(round(16.0 - frame_ms))), _tick)

    root.after(16, _tick)
    root.mainloop()
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Interactive 3D Prosthetic Hand Twin")
    parser.add_argument("--demo", action="store_true", help="Cycle through prosthetic poses in standalone 3D viewer")
    parser.add_argument("--pipe", action="store_true", help="Read live JSON updates from stdin")
    parser.add_argument("--title", type=str, default="3D Prosthetic Glove Twin")
    parser.add_argument("--upright", action="store_true", help="Start in upright Object Grasp 3/4 view")
    args = parser.parse_args()
    raise SystemExit(
        run_tk_3d_viewer(
            demo=args.demo or not args.pipe,
            pipe=args.pipe,
            title=args.title,
            upright=args.upright,
        )
    )
