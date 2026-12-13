"""
Stage 1 Command Prompt Terminal Simulation: Synchronized 4-Dataset EEG & Object Sensory Twin
(nm000178 Reach-and-Grasp + nm000233 Track 4 Grasp MI + BCI IV 2a + BCI IV 2b @ 125 Hz)

Features:
  - Combines ALL FOUR authentic preprocessed EEG datasets simultaneously:
      1) `Preprocessed nm000178 Data set.csv` (Open/Rest, Palmar [Glass], Lateral [Spoon])
      2) `Preprocessed nm000233 Grasp Data set.csv` (Cylindrical [Bottle/Cup], Spherical [Ball], Lumbrical [Card])
      3) `Preprocessed BCI IV 2a Data set.csv` (Left MI 769 [Cube/Spoon], Right MI 770 [Bottle/Glass])
      4) `Preprocessed BCI IV 2b Data set.csv` (Left MI 769 [Spoon/Cube], Right MI 770 [Ball])
  - Real-time LFTD (0.5-3 Hz MRCP) + 6-Band Riemannian Tangent Space decoders combined with
    Unified (BCI IV 2a + 2b) C3/Cz/C4 CSP+CalSVM & 11-ch spatial CSP+CalSVM decoders.
  - Temporal stabilization (posterior EMA + hysteresis dwell lock), calm pacing (~4.5 ticks/s),
    responsive <25 ms hotkey lock controls, and [-/+] speed adjustments.
  - Enhanced 3D multi-object animations (Glass, Spoon, Bottle, Ball, Card, Cube) with optical PTH
    contact sensors, Shore-30A 5-finger FSR grip forces, and upright 3D Tkinter companion.

Usage (Command Prompt):
  python terminal_simulations\\01_eeg_terminal_sim.py
  python terminal_simulations\\01_eeg_terminal_sim.py --port COM3 --speed 1.0
  python terminal_simulations\\01_eeg_terminal_sim.py --auto-test 36
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bci_voice_core import (  # noqa: E402
    POSE_TARGETS,
    STAGE1_ARTIFACT_UV,
    TAU_EEG,
    ArduinoSerialBridge,
    Hand3DBridge,
    NonBlockingKeyReader,
    Stage1EEGTickState,
    SynchronizedStage1EEGEngine,
    bar_meter,
    configure_console,
    render_3d_terminal_hand,
    sparkline,
)


def map_eeg_preview_pose(eeg: Stage1EEGTickState) -> tuple[str, tuple[int, int, int, int, int]]:
    """Map Stage 1 decoded cortical action + target object to distinct grasping-style servo targets."""
    if eeg.artifact:
        return "ARTIFACT_HOLD", POSE_TARGETS["HOLD"]

    if eeg.pred_class == "CYLINDRICAL_GRASP" and eeg.pred_conf >= 0.42:
        obj = eeg.target_object if eeg.target_object != "NONE" else "BOTTLE"
        base_name, tgt = f"CYLINDRICAL GRASP ({obj})", POSE_TARGETS["CYLINDRICAL_GRASP"]
    elif eeg.pred_class == "SPHERICAL_GRASP" and eeg.pred_conf >= 0.42:
        obj = eeg.target_object if eeg.target_object != "NONE" else "BALL"
        base_name, tgt = f"SPHERICAL GRIP ({obj})", POSE_TARGETS["SPHERICAL_GRASP"]
    elif eeg.pred_class == "LUMBRICAL_GRASP" and eeg.pred_conf >= 0.42:
        obj = eeg.target_object if eeg.target_object != "NONE" else "CARD"
        base_name, tgt = f"LUMBRICAL GRASP ({obj})", POSE_TARGETS["LUMBRICAL_GRASP"]
    elif eeg.pred_class == "TRIPOD_PINCH":
        obj = eeg.target_object if eeg.target_object != "NONE" else "CUBE"
        base_name, tgt = f"TRIPOD PINCH ({obj})", POSE_TARGETS["TRIPOD_PINCH"]
    elif eeg.pred_class == "PALMAR_GRASP" and eeg.pred_conf >= 0.42:
        if eeg.target_object == "BOTTLE":
            base_name, tgt = "CYLINDRICAL GRASP (BOTTLE)", POSE_TARGETS["CYLINDRICAL_GRASP"]
        else:
            base_name, tgt = "PALMAR GRASP (GLASS)", POSE_TARGETS["PALMAR_GRASP"]
    elif eeg.pred_class == "LATERAL_GRASP" and eeg.pred_conf >= 0.42:
        base_name, tgt = "LATERAL PINCH (SPOON)", POSE_TARGETS["LATERAL_GRASP"]
    elif eeg.pred_class == "RIGHT_MI" and eeg.pred_conf >= min(TAU_EEG, 0.58):
        if eeg.target_object == "BALL":
            base_name, tgt = "RIGHT MI SPHERICAL (BALL)", POSE_TARGETS["SPHERICAL_GRASP"]
        elif eeg.target_object == "BOTTLE":
            base_name, tgt = "RIGHT MI CYLINDRICAL (BOTTLE)", POSE_TARGETS["CYLINDRICAL_GRASP"]
        else:
            lbl = f"RIGHT MI 770 ({eeg.target_object})" if eeg.target_object != "NONE" else "RIGHT MI GRASP (770)"
            base_name, tgt = lbl, POSE_TARGETS["PALMAR_GRASP"]
    elif eeg.pred_class == "LEFT_MI" and eeg.pred_conf >= min(TAU_EEG, 0.58):
        if eeg.target_object == "CARD":
            base_name, tgt = "LEFT MI LUMBRICAL (CARD)", POSE_TARGETS["LUMBRICAL_GRASP"]
        elif eeg.target_object == "CUBE":
            base_name, tgt = "LEFT MI TRIPOD (CUBE)", POSE_TARGETS["TRIPOD_PINCH"]
        else:
            base_name, tgt = f"LEFT MI PINCH ({eeg.target_object})", POSE_TARGETS["LATERAL_GRASP"]
    else:
        return "REST / OPEN", POSE_TARGETS["OPEN"]

    # Smooth intra-trial pre-shape -> close trajectory during initial approach ticks
    gp = max(0.0, min(1.0, float(eeg.grip_progress)))
    if gp < 0.72:
        pre_frac = 0.28 + 0.38 * (gp / 0.72)
        opn = POSE_TARGETS["OPEN"]
        pre_ang = tuple(int(round(opn[i] + (tgt[i] - opn[i]) * pre_frac)) for i in range(5))
        return f"APPROACH -> {eeg.target_object}", pre_ang  # type: ignore[return-value]
    return base_name, tgt


def build_dashboard(
    engine: SynchronizedStage1EEGEngine,
    eeg: Stage1EEGTickState,
    serial_bridge: ArduinoSerialBridge,
    paused: bool,
    unicode_mode: bool,
    correct_cnt: int,
    total_cnt: int,
    hand3d_status: str = "",
    servo_override: tuple[int, int, int, int, int] | None = None,
    speed_mult: float = 1.0,
) -> Layout:
    """Construct the Rich terminal dashboard for unified 3-dataset Stage 1 EEG + Object Sensory sim."""
    box_style = box.ROUNDED if unicode_mode else box.ASCII

    if paused:
        status_tag, tag_style = "PAUSED", "bold yellow"
    elif eeg.control_mode == "HOTKEY_LOCK":
        status_tag, tag_style = f"HOTKEY LOCKED ({eeg.target_object})", "bold magenta"
    else:
        status_tag, tag_style = "AUTO CYCLE (nm178+233+2a+2b)", "bold green"

    acc_str = f"Match: {correct_cnt}/{total_cnt} ({100.0 * correct_cnt / max(1, total_cnt):.1f}%)" if total_cnt > 0 else "Match: warming up..."
    hdr_txt = Text()
    hdr_txt.append("STAGE 1: 4-DATASET EEG + OBJECT TWIN ", style="bold cyan")
    hdr_txt.append(f"[{status_tag}] ", style=tag_style)
    hdr_txt.append(
        f"| nm178:{engine.nm_holdout_acc*100:.0f}% nm233:{engine.nm233_holdout_acc*100:.0f}% "
        f"2a+2b:{engine.mi_comb_holdout_acc*100:.0f}% | {acc_str} | Spd:{speed_mult:.1f}x",
        style="white",
    )
    header = Panel(hdr_txt, box=box_style, border_style="cyan")

    # Top-Left: Cortical EEG Signals (C3 / Cz / C4 view of synchronized bus)
    waves = engine.recent_waveforms(n_samples=80)
    sig_table = Table.grid(expand=True, padding=(0, 1))
    sig_table.add_column(width=10, style="bold")
    sig_table.add_column(ratio=1)
    sig_table.add_column(width=28)

    ch_info = [
        ("C3 (Left)", waves[0], eeg.rms_c3_uv, eeg.mu_power[0], eeg.beta_power[0], "bright_green"),
        ("Cz (Mid)", waves[1], eeg.rms_cz_uv, eeg.mu_power[1], eeg.beta_power[1], "bright_yellow"),
        ("C4 (Right)", waves[2], eeg.rms_c4_uv, eeg.mu_power[2], eeg.beta_power[2], "bright_magenta"),
    ]
    for name, arr, rms_v, mu_v, be_v, color in ch_info:
        sp = sparkline(arr, width=42, unicode_mode=unicode_mode)
        metrics_s = f"RMS:{rms_v:5.1f}uV Mu:{mu_v:4.1f} Be:{be_v:4.1f}"
        sig_table.add_row(Text(name, style=color), Text(sp, style=color), Text(metrics_s, style="dim white"))

    sig_table.add_row(
        Text("Trial Info", style="bold white"),
        Text(
            f"[{eeg.source_dataset}] #{eeg.trial_idx:03d} {eeg.trial_true_name} | "
            f"t={eeg.t_sec:+.2f}s / +3.50s",
            style="white",
        ),
        Text(f"Peak:{eeg.peak_uv:5.1f}uV", style="red" if eeg.artifact else "green"),
    )
    sig_table.add_row(
        Text("Cortical", style="bold white"),
        Text(
            f"MRCP(Cz): {eeg.mrcp_cz_uv:+5.1f}uV | ERD C3:{eeg.erd_c3_pct:+5.0f}% C4:{eeg.erd_c4_pct:+5.0f}% | Lat:{eeg.lat_index:+.2f}",
            style="cyan",
        ),
        Text(
            "ARTIFACT BLOCKED" if eeg.artifact else f"EOG Guard (<{STAGE1_ARTIFACT_UV:.0f}uV):OK",
            style="bold red" if eeg.artifact else "bold green",
        ),
    )
    sig_panel = Panel(
        sig_table,
        title="Synchronized Sensorimotor Cortex EEG (125 Hz | nm000178 + nm000233 + BCI IV 2a + 2b | EOG/A2 Removed)",
        box=box_style,
        border_style="blue",
    )

    # Mid-Left: Stabilized 8-Posterior Classifier Readout (nm000178 + nm000233 + BCI IV 2a/2b)
    dec_table = Table.grid(expand=True, padding=(0, 1))
    dec_table.add_column(width=23, style="bold")
    dec_table.add_column(ratio=1)
    dec_table.add_column(width=9, justify="right")

    dec_table.add_row(Text("P(OPEN / REST)", style="dim white"), Text(bar_meter(eeg.p_rest, 24, unicode_mode), style="white"), f"{eeg.p_rest*100:5.1f}%")
    dec_table.add_row(Text("P(PALMAR / Glass)", style="bright_cyan"), Text(bar_meter(eeg.p_palmar, 24, unicode_mode), style="bright_cyan"), f"{eeg.p_palmar*100:5.1f}%")
    dec_table.add_row(Text("P(LATERAL / Spoon)", style="bright_yellow"), Text(bar_meter(eeg.p_lateral, 24, unicode_mode), style="bright_yellow"), f"{eeg.p_lateral*100:5.1f}%")
    dec_table.add_row(Text("P(CYLINDRICAL / Bottle)", style="cyan"), Text(bar_meter(eeg.p_cylindrical, 24, unicode_mode), style="cyan"), f"{eeg.p_cylindrical*100:5.1f}%")
    dec_table.add_row(Text("P(SPHERICAL / Ball)", style="bright_blue"), Text(bar_meter(eeg.p_spherical, 24, unicode_mode), style="bright_blue"), f"{eeg.p_spherical*100:5.1f}%")
    dec_table.add_row(Text("P(LUMBRICAL / Card)", style="bright_white"), Text(bar_meter(eeg.p_lumbrical, 24, unicode_mode), style="bright_white"), f"{eeg.p_lumbrical*100:5.1f}%")
    dec_table.add_row(Text("P(LEFT MI 769 / Cube)", style="bright_green"), Text(bar_meter(eeg.p_left_mi, 24, unicode_mode), style="bright_green"), f"{eeg.p_left_mi*100:5.1f}%")
    dec_table.add_row(Text("P(RIGHT MI 770 2a+2b)", style="bright_magenta"), Text(bar_meter(eeg.p_right_mi, 24, unicode_mode), style="bright_magenta"), f"{eeg.p_right_mi*100:5.1f}%")

    pred_style = "bold red" if eeg.artifact else ("bold green" if eeg.pred_class != "REST" else "bold yellow")
    dec_table.add_row(
        Text("Stabilized Action", style="bold"),
        Text(f"{eeg.pred_class} ({eeg.pred_conf*100:.0f}%) | Hysteresis+EMA", style=pred_style),
        f"{eeg.infer_ms:4.1f} ms",
    )
    dec_panel = Panel(dec_table, title="Unified Decoder (nm178+nm233 LFTD-RiemTS & 2a+2b CSP+SVM)", box=box_style, border_style="green")

    # Bottom-Left: Physical Object Sensory & Shore-30A Tactile Feedback
    f_th, f_ix, f_md, f_rg, f_pk = eeg.finger_forces_n
    obj_tbl = Table.grid(expand=True, padding=(0, 1))
    obj_tbl.add_column(width=18, style="bold")
    obj_tbl.add_column(ratio=1)
    obj_col = "bold bright_cyan" if eeg.object_contact else ("bold yellow" if eeg.target_object != "NONE" else "dim white")
    obj_tbl.add_row(
        Text("Stimulus Object", style="white"),
        Text(f"{eeg.target_object:<8} | Optical PTH: {eeg.pth_sensor} | Ovrd: {engine.object_override or 'AUTO'}", style=obj_col),
    )
    obj_tbl.add_row(
        Text("Tactile FSR (N)", style="white"),
        Text(
            f"TH:{f_th:3.1f}  IX:{f_ix:3.1f}  MD:{f_md:3.1f}  RG:{f_rg:3.1f}  PK:{f_pk:3.1f}  | Total: {eeg.total_grip_force_n:4.1f} N",
            style="bright_green" if eeg.object_contact else "dim white",
        ),
    )
    obj_tbl.add_row(
        Text("Contact Phase", style="white"),
        Text(f"{eeg.contact_phase}  |  Slip Guard: {eeg.slip_guard}", style="bold green" if eeg.object_contact else ("bold red" if eeg.artifact else "yellow")),
    )
    sensory_panel = Panel(obj_tbl, title="Object Sensory & Tactile Feedback (PTH Photo-Sensors + FSR Grip)", box=box_style, border_style="magenta")

    # Right: Sharp 36x15 3/4 Radial-Palmar 3D Hand + Physical Object Animation + Uno UART
    pose_name, target_angles = map_eeg_preview_pose(eeg)
    angles = servo_override if servo_override is not None else target_angles
    t_now = time.monotonic()
    azim_orbit = 32.0 + 18.0 * math.sin(t_now * 0.45)
    elev_orbit = 16.0 + 3.0 * math.cos(t_now * 0.35)
    hand_3d = render_3d_terminal_hand(
        angles,
        pose_name,
        unicode_mode=unicode_mode,
        azim_deg=azim_orbit,
        elev_deg=elev_orbit,
        width_cols=36,
        rows_chars=15,
        t_anim=t_now,
        target_object=eeg.target_object,
        object_contact=eeg.object_contact,
        grip_progress=eeg.grip_progress,
    )
    hand_txt = Text.assemble(
        hand_3d,
        ("\n\n", ""),
        ("Preview Pose : ", "bold white"),
        (f"{pose_name}\n", "bold cyan"),
        ("Target Object: ", "bold white"),
        (f"{eeg.target_object} ({eeg.contact_phase})\n", "bold green" if eeg.object_contact else "yellow"),
        ("3D Viewport  : ", "bold white"),
        (f"{hand3d_status or 'Embedded 36x30 3D + Tk Orbit'}\n", "dim cyan"),
        ("Uno UART     : ", "bold white"),
        (f"{serial_bridge.status_msg}\n", "white"),
        ("Last TX Line : ", "bold white"),
        (f"{serial_bridge.last_tx or '(none)'}", "green"),
    )
    right_panel = Panel(hand_txt, title="3D Prosthetic Glove + Object Twin (3/4 Palm View)", box=box_style, border_style="yellow")

    footer_txt = (
        "[Space] Pause | [1] Rest | [2/G] Glass(Palm) | [3/K] Spoon(Lat) | [4/T] Bottle(Cyl) | [5/S] Ball(Sph) | "
        "[6/D] Card(Lum) | [7] Cube(Tri) | [L/R] MI | [O] Obj | [B] Blink | [A] Auto | [N/P] +/-Trial | [-/+] Spd | [Q] Quit"
    )
    footer = Panel(Text(footer_txt, style="bold white"), box=box_style, border_style="dim")

    body = Layout()
    left_col = Layout()
    left_col.split_column(Layout(sig_panel, ratio=3), Layout(dec_panel, ratio=4), Layout(sensory_panel, ratio=2))
    body.split_row(Layout(left_col, ratio=11), Layout(right_panel, ratio=9))

    root = Layout()
    root.split_column(Layout(header, size=3), body, Layout(footer, size=3))
    return root


def run_auto_test(
    engine: SynchronizedStage1EEGEngine,
    serial_bridge: ArduinoSerialBridge,
    console: Console,
    steps: int,
) -> int:
    """Run deterministic Stage 1 verification across nm000178, BCI IV 2a, BCI IV 2b & all 5 objects."""
    console.print(f"[bold cyan]Stage 1 Unified 4-Dataset Auto-Test[/bold cyan] | Source: {engine.data_source_note}")
    console.print(
        f"Models Trained -> nm000178 LFTD+RiemTS: [bold green]{engine.nm_holdout_acc*100:.2f}%[/bold green] | "
        f"nm000233 ({engine.nm233_subject_id}) LFTD+RiemTS: [bold green]{engine.nm233_holdout_acc*100:.2f}%[/bold green] | "
        f"Pooled BCI-2a+2b C3/Cz/C4 CSP+SVM: [bold green]{engine.mi_comb_holdout_acc*100:.2f}%[/bold green] "
        f"(2a {engine.mi_2a_acc*100:.2f}%, 2b {engine.mi_2b_acc*100:.2f}%)"
    )

    latencies = []
    artifact_caught = 0
    contact_ticks = 0
    servo_sim = [0.0, 0.0, 0.0, 0.0, 0.0]

    # Deterministic scenario covering ALL 4 authentic datasets + ALL 6 objects & grasping styles + Blink + Rest
    step_span = max(4, steps // 9)
    transitions = {
        0: "PALMAR",                 # nm000178 Palmar -> GLASS
        step_span: "LATERAL",        # nm000178 Lateral -> SPOON
        2 * step_span: "CYLINDRICAL",  # nm000233 Cylindrical -> BOTTLE
        3 * step_span: "SPHERICAL",    # nm000233 Spherical -> BALL
        4 * step_span: "LUMBRICAL",    # nm000233 Lumbrical -> CARD
        5 * step_span: "CUBE",         # BCI_IV_2a Left MI Tripod -> CUBE
        6 * step_span: "RIGHT_2B",     # BCI_IV_2b Right MI -> BALL
        7 * step_span: "BLINK",        # EOG 1023 -> ARTIFACT
        min(steps - 3, 8 * step_span): "REST",
    }

    for step_idx in range(steps):
        if step_idx in transitions:
            engine.set_override_mode(transitions[step_idx], lock=True)

        eeg = engine.step(advance_samples=9, servo_angles=tuple(int(round(a)) for a in servo_sim))
        pose_name, tgt = map_eeg_preview_pose(eeg)
        for i_s in range(5):
            servo_sim[i_s] += (float(tgt[i_s]) - servo_sim[i_s]) * 0.48

        pkt = serial_bridge.format_eeg_packet(eeg)
        serial_bridge.send_line(pkt)
        latencies.append(eeg.infer_ms)
        if eeg.artifact:
            artifact_caught += 1
        if eeg.object_contact:
            contact_ticks += 1

        if (
            step_idx in transitions
            or (step_idx + 2) in transitions
            or (step_idx == steps - 1)
            or eeg.artifact
        ):
            console.print(
                f"  tick={step_idx:02d} [{eeg.source_dataset:<11}] true={eeg.trial_true_name:<25} "
                f"pred={eeg.pred_class:<14} ({eeg.pred_conf:.2f}) obj={eeg.target_object:<6} "
                f"pth=[{eeg.pth_sensor:<25}] force={eeg.total_grip_force_n:4.1f}N ({eeg.infer_ms:.1f}ms)"
            )

    console.print(
        f"\n[bold green]Stage 1 Auto-Test Complete[/bold green] | Ticks={steps} | "
        f"Avg Decode Latency={sum(latencies)/len(latencies):.2f} ms | "
        f"Artifact Guard Blocks={artifact_caught} | Object Contact Ticks={contact_ticks}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Synchronized 4-Dataset EEG & Object Simulation")
    parser.add_argument("--port", type=str, default=None, help="Arduino Uno serial port (e.g. COM3)")
    parser.add_argument("--auto-serial", action="store_true", help="Auto-detect connected Arduino Uno COM port")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default 1.0)")
    parser.add_argument("--ascii", action="store_true", help="Force plain ASCII rendering")
    parser.add_argument("--auto-test", type=int, default=0, metavar="N", help="Run N non-interactive verification ticks")
    parser.add_argument("--no-3d", action="store_true", help="Disable interactive 3D companion viewport")
    args = parser.parse_args()

    unicode_mode = configure_console(force_ascii=args.ascii)
    console = Console(safe_box=not unicode_mode)

    console.print("[cyan]Loading combined nm000178 + nm000233 + BCI IV 2a + BCI IV 2b cortical datasets...[/cyan]")
    engine = SynchronizedStage1EEGEngine()
    serial_bridge = ArduinoSerialBridge(port=args.port, auto_detect=args.auto_serial)
    hand3d = Hand3DBridge(
        enabled=(not args.no_3d and args.auto_test == 0),
        stage_name="Stage 1: 4-Dataset EEG + Object Twin",
        upright=True,
    )

    try:
        if args.auto_test > 0:
            return run_auto_test(engine, serial_bridge, console, args.auto_test)

        keys = NonBlockingKeyReader()
        paused = False
        correct_cnt = 0
        total_cnt = 0
        speed_mult = max(0.35, min(2.5, float(args.speed)))

        eeg = engine.step(advance_samples=9)
        pose_name, target_angles = map_eeg_preview_pose(eeg)
        servo_preview = [float(a) for a in target_angles]
        servo_tuple = tuple(int(round(a)) for a in servo_preview)
        hand3d.update(
            servos=servo_tuple,
            state=pose_name,
            rule=f"STAGE1_{eeg.source_dataset.upper()}",
            p_eeg=0.0 if eeg.artifact else eeg.pred_conf,
            latency_ms=eeg.infer_ms,
            target_object=eeg.target_object,
            object_contact=eeg.object_contact,
            grip_force_n=eeg.total_grip_force_n,
            pth_sensor=eeg.pth_sensor,
            sensory_phase=eeg.contact_phase,
            grip_progress=eeg.grip_progress,
            finger_forces=eeg.finger_forces_n,
        )

        with Live(
            build_dashboard(engine, eeg, serial_bridge, paused, unicode_mode, correct_cnt, total_cnt, hand3d.status_msg, servo_tuple, speed_mult),
            console=console,
            refresh_per_second=12,
            screen=console.is_terminal,
        ) as live:
            running = True
            while running:
                tick_sec = 0.22 / max(0.35, speed_mult)
                deadline = time.perf_counter() + tick_sec
                force_refresh = False

                # Poll keyboard smoothly every ~25 ms so hotkeys react instantly despite calm cadence
                while True:
                    k = keys.read_key()
                    if k:
                        ku = k.upper()
                        if ku == "Q" or k == "\x03":
                            running = False
                            break
                        elif ku == " ":
                            paused = not paused
                        elif ku == "N":
                            engine.next_trial()
                        elif ku == "P":
                            engine.prev_trial()
                        elif ku in ("0", "1"):
                            engine.set_override_mode("REST", lock=True)
                        elif ku in ("2", "G"):
                            engine.set_override_mode("PALMAR", lock=True)
                        elif ku in ("3", "K"):
                            engine.set_override_mode("LATERAL", lock=True)
                        elif ku in ("4", "T"):
                            engine.set_override_mode("CYLINDRICAL", lock=True)
                        elif ku in ("5", "S"):
                            engine.set_override_mode("SPHERICAL", lock=True)
                        elif ku in ("6", "D"):
                            engine.set_override_mode("LUMBRICAL", lock=True)
                        elif ku == "7":
                            engine.set_override_mode("CUBE", lock=True)
                        elif ku == "L":
                            engine.set_override_mode("LEFT", lock=True)
                        elif ku == "R":
                            engine.set_override_mode("RIGHT", lock=True)
                        elif ku == "O":
                            engine.cycle_object_override()
                        elif ku == "B":
                            engine.set_override_mode("BLINK", lock=True)
                        elif ku in ("A", "C"):
                            engine.set_override_mode("AUTO", lock=False)
                        elif ku in ("-", "_"):
                            speed_mult = max(0.35, round(speed_mult - 0.15, 2))
                        elif ku in ("+", "="):
                            speed_mult = min(2.5, round(speed_mult + 0.15, 2))
                        force_refresh = True
                        if not paused:
                            break
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    # Keep Tkinter 3D viewport smooth during idle wait slices
                    if hand3d.enabled:
                        hand3d.update(
                            servos=servo_tuple,
                            state=pose_name,
                            rule=f"STAGE1_{eeg.source_dataset.upper()}",
                            p_eeg=0.0 if eeg.artifact else eeg.pred_conf,
                            latency_ms=eeg.infer_ms,
                            target_object=eeg.target_object,
                            object_contact=eeg.object_contact,
                            grip_force_n=eeg.total_grip_force_n,
                            pth_sensor=eeg.pth_sensor,
                            sensory_phase=eeg.contact_phase,
                            grip_progress=eeg.grip_progress,
                            finger_forces=eeg.finger_forces_n,
                        )
                    time.sleep(min(0.035, rem))

                if not running:
                    break

                if not paused:
                    eeg = engine.step(advance_samples=9, servo_angles=tuple(int(round(a)) for a in servo_preview))
                    serial_bridge.send_line(serial_bridge.format_eeg_packet(eeg))
                    pose_name, target_angles = map_eeg_preview_pose(eeg)
                    for idx_s in range(5):
                        servo_preview[idx_s] += (float(target_angles[idx_s]) - servo_preview[idx_s]) * 0.34
                    servo_tuple = tuple(int(round(a)) for a in servo_preview)
                    if (not eeg.artifact) and eeg.t_sec >= 1.25 and eeg.trial_true_label in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):
                        total_cnt += 1
                        expected_map = {
                            0: "REST",
                            1: "PALMAR_GRASP",
                            2: "LATERAL_GRASP",
                            3: "LEFT_MI",
                            4: "RIGHT_MI",
                            5: "SPHERICAL_GRASP",
                            6: "LEFT_MI",
                            7: "RIGHT_MI",
                            8: "CYLINDRICAL_GRASP",
                            9: "LUMBRICAL_GRASP",
                        }
                        if eeg.pred_class == expected_map[eeg.trial_true_label]:
                            correct_cnt += 1
                else:
                    pose_name, _ = map_eeg_preview_pose(eeg)
                    servo_tuple = tuple(int(round(a)) for a in servo_preview)

                hand3d.update(
                    servos=servo_tuple,
                    state=pose_name,
                    rule=f"STAGE1_{eeg.source_dataset.upper()}",
                    p_eeg=0.0 if eeg.artifact else eeg.pred_conf,
                    latency_ms=eeg.infer_ms,
                    target_object=eeg.target_object,
                    object_contact=eeg.object_contact,
                    grip_force_n=eeg.total_grip_force_n,
                    pth_sensor=eeg.pth_sensor,
                    sensory_phase=eeg.contact_phase,
                    grip_progress=eeg.grip_progress,
                    finger_forces=eeg.finger_forces_n,
                )
                if (not paused) or force_refresh:
                    live.update(build_dashboard(engine, eeg, serial_bridge, paused, unicode_mode, correct_cnt, total_cnt, hand3d.status_msg, servo_tuple, speed_mult))
    except KeyboardInterrupt:
        pass
    finally:
        hand3d.close()
        serial_bridge.close()

    console.print("\n[bold cyan]Stage 1 Synchronized 3-Dataset EEG Simulation exited cleanly.[/bold cyan]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
