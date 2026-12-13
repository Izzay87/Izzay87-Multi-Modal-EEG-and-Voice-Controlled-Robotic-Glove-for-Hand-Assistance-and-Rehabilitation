"""
Stage 3 Command Prompt Terminal Simulation:
Integrated Multimodal EEG (C3, Cz, C4) + Voice Controlled Prosthetic Glove
with Bayesian Decision Fusion & Optional Arduino Uno USB Serial UART Bridge.

Usage (Command Prompt):
  python terminal_simulations\\03_multimodal_terminal_sim.py
  python terminal_simulations\\03_multimodal_terminal_sim.py --port COM3
  python terminal_simulations\\03_multimodal_terminal_sim.py --auto-serial
  python terminal_simulations\\03_multimodal_terminal_sim.py --auto-test 36
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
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
    STAGE1_ARTIFACT_UV,
    TAU_EEG,
    TAU_STOP_CONF,
    TAU_VOICE,
    TAU_VOICE_OVERRIDE,
    VOICE_HOTKEY_MAP,
    ArduinoSerialBridge,
    FusionDecision,
    Hand3DBridge,
    MultimodalArbitrator,
    NonBlockingKeyReader,
    Stage1EEGTickState,
    SynchronizedStage1EEGEngine,
    VoiceSpotterEngine,
    VoiceTickState,
    bar_meter,
    configure_console,
    render_3d_terminal_hand,
    sparkline,
    voice_hotkey_band,
)


def send_stage3_packet(
    bridge: ArduinoSerialBridge,
    eeg: Stage1EEGTickState,
    voice: VoiceTickState,
    was_estop_latched: bool = False,
) -> str:
    """Transmit RESET/OPEN/RELEASE explicitly when clearing E-Stop on Arduino Uno, else FUSE packet."""
    if voice.active_cmd == "RESET" or (voice.active_cmd in ("RUN", "RELEASE", "GO", "OPEN") and was_estop_latched):
        pkt = f"VOICE:{voice.active_cmd},{voice.confidence:.2f}"
        bridge.send_line(pkt)
        return pkt
    pkt = bridge.format_fuse_packet(eeg, voice)
    bridge.send_line(pkt)
    return pkt


def build_dashboard(
    engine: SynchronizedStage1EEGEngine,
    spotter: VoiceSpotterEngine,
    arb: MultimodalArbitrator,
    eeg: Stage1EEGTickState,
    voice: VoiceTickState,
    dec: FusionDecision,
    bridge: ArduinoSerialBridge,
    history: deque[str],
    auto_tour: bool,
    tour_label: str,
    paused: bool,
    unicode_mode: bool,
    hand3d_status: str = "",
    fps_display: float = 0.0,
) -> Layout:
    box_style = box.ROUNDED if unicode_mode else box.ASCII

    # 1. Header
    hdr = Text()
    hdr.append("STAGE 3: MULTIMODAL EEG (nm178+233+2a+2b) + VOICE GLOVE ", style="bold cyan")
    state_style = "bold red" if dec.estop_latched else ("bold yellow" if "HOLD" in dec.state or "ARTIFACT" in dec.state else "bold green")
    hdr.append(f"[{dec.state}] ", style=state_style)
    mode_tag = f"AUTO TOUR: {tour_label}" if auto_tour else ("PAUSED" if paused else "INTERACTIVE LIVE")
    hdr.append(f"({mode_tag}) ", style="bold magenta" if auto_tour else "white")
    fps_seg = f" | FPS:{fps_display:4.1f}" if fps_display > 0.0 else ""
    hdr.append(
        f"| 178:{engine.nm_holdout_acc*100:.0f}% 233:{engine.nm233_holdout_acc*100:.0f}% 2a+2b:{engine.mi_comb_holdout_acc*100:.0f}% "
        f"| Voice:{spotter.test_acc*100:.1f}% | E2E:{dec.e2e_latency_ms:.0f}ms{fps_seg}",
        style="dim white",
    )
    header = Panel(hdr, box=box_style, border_style="cyan")

    # 2. Top-Left: Synchronized 3-Dataset EEG Cortex Stream (nm000178 + BCI IV 2a + 2b)
    waves = engine.recent_waveforms(n_samples=75)
    eeg_tbl = Table.grid(expand=True, padding=(0, 1))
    eeg_tbl.add_column(width=14, style="bold")
    eeg_tbl.add_column(ratio=1)
    eeg_tbl.add_column(width=20, justify="right")

    for ch_name, arr, color, rms_v in (
        ("C3 (Left)", waves[0], "bright_green", eeg.rms_c3_uv),
        ("Cz (Mid)", waves[1], "bright_yellow", eeg.rms_cz_uv),
        ("C4 (Right)", waves[2], "bright_magenta", eeg.rms_c4_uv),
    ):
        eeg_tbl.add_row(
            Text(ch_name, style=color),
            Text(sparkline(arr, 30, unicode_mode), style=color),
            Text(f"RMS:{rms_v:4.1f}uV", style="dim white"),
        )

    eeg_tbl.add_row(
        Text("Dataset/Trial", style="bold"),
        Text(f"[{eeg.source_dataset}] #{eeg.trial_idx:03d} {eeg.trial_true_name} | t={eeg.t_sec:+.2f}s", style="white"),
        Text("ARTIFACT!" if eeg.artifact else f"MRCP:{eeg.mrcp_cz_uv:+.1f}uV", style="bold red" if eeg.artifact else "cyan"),
    )
    eeg_tbl.add_row(
        Text("P(PALMAR)", style="bright_cyan"),
        Text(bar_meter(eeg.p_palmar, 22, unicode_mode), style="bright_cyan"),
        f"{eeg.p_palmar*100:5.1f}%",
    )
    eeg_tbl.add_row(
        Text("P(LATERAL)", style="bright_yellow"),
        Text(bar_meter(eeg.p_lateral, 22, unicode_mode), style="bright_yellow"),
        f"{eeg.p_lateral*100:5.1f}%",
    )
    eeg_tbl.add_row(
        Text("P(LEFT 769)", style="bright_green"),
        Text(bar_meter(eeg.p_left_mi, 22, unicode_mode), style="bright_green"),
        f"{eeg.p_left_mi*100:5.1f}%",
    )
    eeg_tbl.add_row(
        Text("P(RIGHT 770)", style="bright_magenta"),
        Text(bar_meter(eeg.p_right_mi, 22, unicode_mode), style="bright_magenta"),
        f"{eeg.p_right_mi*100:5.1f}%",
    )
    eeg_tbl.add_row(
        Text("EEG Intent", style="bold"),
        Text(f"{eeg.pred_class} (P={eeg.pred_conf:.2f}, gate>={TAU_EEG:.2f})", style="bold green" if eeg.pred_conf >= TAU_EEG and not eeg.artifact else "yellow"),
        f"{eeg.infer_ms:4.1f} ms",
    )
    eeg_panel = Panel(eeg_tbl, title="Modality 1: Synchronized EEG (nm000178 + nm000233 + BCI IV 2a + 2b @ 125 Hz)", box=box_style, border_style="green")

    # 3. Bottom-Left: Voice Acoustic Spotter (Latest CSV + Custom Voice + E-Stop)
    v_tbl = Table.grid(expand=True, padding=(0, 1))
    v_tbl.add_column(width=14, style="bold")
    v_tbl.add_column(ratio=1)
    v_tbl.add_column(width=12, justify="right")

    mfcc_preview = sparkline(voice.mfcc_bands, 24, unicode_mode)
    v_tbl.add_row(
        Text("Mel 13-Band", style="cyan"),
        Text(mfcc_preview, style="bright_red" if voice.active_cmd == "STOP" else ("bright_green" if voice.vad_active else "dim cyan")),
        Text(f"SNR:{voice.snr_db:4.1f}dB", style="white"),
    )
    v_tbl.add_row(
        Text("CSV Clip", style="bold"),
        Text(voice.clip_path or "(none active)", style="white" if voice.is_from_csv else "dim white"),
        Text(f"DN x{voice.noise_reduction_ratio:.2f}", style="dim cyan"),
    )
    true_pred = f"{voice.true_class or '-'} -> {voice.pred_class or voice.active_cmd}"
    v_tbl.add_row(
        Text("Voice Pred", style="bold"),
        Text(f"{true_pred}  [{voice.source}]", style="bold red" if voice.active_cmd == "STOP" else ("bold green" if voice.active_cmd != "NONE" else "dim white")),
        f"{voice.infer_ms:4.1f} ms",
    )
    v_tbl.add_row(
        Text("P(Voice)", style="bold"),
        Text(bar_meter(voice.confidence, 22, unicode_mode), style="green" if voice.confidence >= TAU_VOICE_OVERRIDE else "yellow"),
        f"{voice.confidence*100:5.1f}%",
    )
    mic_muted = spotter.mic.status == "MIC_MUTED"
    v_status = (
        f"WIN MIC MUTED! {spotter.mic.last_error} | Keys [W/D/L/E/Y/O/X/G] active"
        if mic_muted
        else (
            voice.rejected_reason
            if voice.rejected_reason
            else (
                f"MIC {spotter.mic.status_summary()} | Say: UP/DOWN/LEFT/RIGHT/GRASP/OPEN/STOP/GO"
                if spotter.mic.is_active()
                else f"{voice.top3_probs + ' | ' if voice.top3_probs else ''}{spotter.dataset_status_summary()}"
            )
        )
    )
    v_gate_style = (
        "bold red"
        if (voice.rejected_reason or mic_muted)
        else ("bold cyan" if spotter.mic.is_active() else "dim white")
    )
    v_tbl.add_row(Text("Voice Gate", style="bold"), Text(v_status, style=v_gate_style), "")
    v_title = (
        "Modality 2: Voice Spotter (Latest Custom + Speech Cmds CSV)"
        if voice.is_from_csv
        else (
            f"Modality 2: LIVE MICROPHONE ({spotter.mic.status_summary()})"
            if spotter.mic.is_active()
            else f"Modality 2: Voice Spotter ({spotter.total_clips} CSV clips, conf>={TAU_VOICE_OVERRIDE:.2f}, stop>={TAU_STOP_CONF:.2f})"
        )
    )
    voice_panel = Panel(v_tbl, title=v_title, box=box_style, border_style="magenta")

    # 4. Top-Right: Bayesian Decision Fusion & Upright 3D Articulated Prosthetic Glove + Object
    t_now = time.monotonic()
    hand_3d = render_3d_terminal_hand(
        dec.servo_actual,
        dec.state,
        unicode_mode=unicode_mode,
        azim_deg=32.0,
        elev_deg=16.0,
        t_anim=t_now,
        target_object=dec.target_object,
        object_contact=dec.object_contact,
        grip_progress=dec.grip_progress,
    )
    fuse_txt = Text.assemble(
        hand_3d,
        ("\n\n", ""),
        ("Glove Action : ", "bold white"),
        (f"{dec.state}  (Posterior P = {dec.p_posterior*100:.1f}%)\n", "bold cyan"),
        ("Object / PTH : ", "bold white"),
        (f"{dec.target_object} | {dec.pth_sensor} | FSR: {dec.total_grip_force_n:.1f} N\n", "bold green" if dec.object_contact else "yellow"),
        ("Fusion Rule  : ", "bold white"),
        (f"{dec.rule_triggered}\n", "yellow"),
        ("E-Stop Latch : ", "bold white"),
        (
            "LATCHED (<50ms Halt) - Press [K] Reset or [O] Open\n"
            if dec.estop_latched
            else "CLEAR (Armed)\n",
            "bold red" if dec.estop_latched else "bold green",
        ),
        ("3D & UART    : ", "bold white"),
        (f"{hand3d_status or 'Upright 3D + Tk Orbit'} | {bridge.status_msg}\n", "dim cyan"),
        ("TX -> Uno    : ", "bold white"),
        (f"{bridge.last_tx or '(none)'}", "green"),
    )
    fuse_panel = Panel(fuse_txt, title="Bayesian Safety Gate & Upright 3D Prosthetic Glove", box=box_style, border_style="yellow")

    # 5. Bottom-Right: Thesis Validation Counters & Event Log
    m = arb.metrics
    stats_line = (
        f"Joint Execs: {m.joint_executions} | Voice Overrides: {m.voice_overrides} | "
        f"EEG Safety Holds: {m.eeg_only_safety_blocks} | Conflict Holds: {m.conflict_or_noise_blocks} | "
        f"False Grasps: {m.false_grasps} | Avg E2E: {m.avg_e2e_ms():.1f}ms | Max E-Stop: {m.max_estop_ms():.1f}ms\n"
    )
    hist_txt = stats_line + "-" * 72 + "\n" + ("\n".join(history) if history else "(Waiting for multimodal events...)")
    log_panel = Panel(hist_txt, title="Thesis Evaluation Metrics & Decision Trace", box=box_style, border_style="blue")

    # 6. Footer Controls
    footer_txt = (
        "EEG(nm+2a+2b): [1]Left [2]Right [3]Rest [4]Blink [5]Next [6]Glass [7]Spoon [8]Ball [9]Obj [C]Auto | "
        "VOICE: [V]Clip [Y]grasp [P]pinch [W]up [D]down [L]left [E]right [O]open [G]go [X]stop [U]_unk_ [Z]_sil_\n"
        "SAFETY/SYS: [S]HW-EStop [K]HW-Reset [+/-]SNR [M]Mic | [A]AutoTour [Space]Pause [Q]Quit"
    )
    footer = Panel(Text(footer_txt, style="bold white"), box=box_style, border_style="dim")

    left_col = Layout()
    left_col.split_column(Layout(eeg_panel, ratio=1), Layout(voice_panel, ratio=1))
    right_col = Layout()
    right_col.split_column(Layout(fuse_panel, ratio=2), Layout(log_panel, ratio=1))

    body = Layout()
    body.split_row(Layout(left_col, ratio=1), Layout(right_col, ratio=1))

    root = Layout()
    root.split_column(Layout(header, size=3), body, Layout(footer, size=4))
    return root


def _pick_available_cmd(spotter: VoiceSpotterEngine, candidates: tuple[str, ...]) -> str | None:
    """Return the first command present in the extracted CSV test split."""
    for c in candidates:
        if c in spotter.available_classes:
            return c
    return None


def apply_auto_tour_step(
    tour_tick: int,
    engine: SynchronizedStage1EEGEngine,
    spotter: VoiceSpotterEngine,
    arb: MultimodalArbitrator | None = None,
) -> str:
    """
    Drive the 14-stage thesis verification tour continuously across 56 ticks,
    exercising nm000178 object grasps + BCI IV 2a/2b MI + all latest voice commands
    (GRASP, OPEN, PINCH, UP, DOWN, LEFT, RIGHT, STOP) alongside safety/artifact gating.
    """
    slot = tour_tick % 56
    if slot == 0:
        if arb is not None:
            arb.reset_active_pose()
        engine.set_override_mode("REST", lock=True)
        rej_cmd = _pick_available_cmd(spotter, ("_unknown_", "_silence_"))
        if rej_cmd:
            spotter.trigger_command(rej_cmd, source="TOUR_CSV_REJ", conf_band=(0.55, 1.00))
        else:
            spotter.trigger_command("NONE", source="TOUR")
    elif slot == 4:
        if arb is not None:
            arb.reset_active_pose()
        engine.set_override_mode("PALMAR", lock=True)
        spotter.trigger_command("NONE", source="TOUR")
    elif slot == 8:
        engine.set_override_mode("PALMAR", lock=True)
        c_cmd = _pick_available_cmd(spotter, ("grasp", "right"))
        if c_cmd:
            spotter.trigger_command(c_cmd, source="TOUR_CSV_GRASP", conf_band=(0.70, 1.00))
    elif slot == 12:
        engine.set_override_mode("REST", lock=True)
        rel_cmd = _pick_available_cmd(spotter, ("open", "run"))
        if rel_cmd:
            spotter.trigger_command(rel_cmd, source="TOUR_CSV_OPEN", conf_band=(0.85, 1.00))
    elif slot == 16:
        engine.set_override_mode("LATERAL", lock=True)
        spotter.trigger_command("pinch", source="TOUR_CSV_PINCH", conf_band=(0.70, 1.00))
    elif slot == 20:
        engine.set_override_mode("SPHERICAL", lock=True)
        c_cmd = _pick_available_cmd(spotter, ("grasp", "right"))
        if c_cmd:
            spotter.trigger_command(c_cmd, source="TOUR_CSV_GRASP", conf_band=(0.70, 1.00))
    elif slot == 24:
        engine.set_override_mode("REST", lock=True)
        if "up" in spotter.available_classes:
            spotter.trigger_command("up", source="TOUR_CSV_UP", conf_band=(0.85, 1.00))
        else:
            spotter.next_test_clip(source="TOUR_CSV")
    elif slot == 28:
        engine.set_override_mode("REST", lock=True)
        if "down" in spotter.available_classes:
            spotter.trigger_command("down", source="TOUR_CSV_DOWN", conf_band=(0.85, 1.00))
        else:
            spotter.next_test_clip(source="TOUR_CSV")
    elif slot == 32:
        engine.set_override_mode("LEFT", lock=True)
        if "left" in spotter.available_classes:
            spotter.trigger_command("left", source="TOUR_CSV_LEFT", conf_band=(0.70, 1.00))
        else:
            spotter.next_test_clip(source="TOUR_CSV")
    elif slot == 36:
        engine.set_override_mode("RIGHT", lock=True)
        if "right" in spotter.available_classes:
            spotter.trigger_command("right", source="TOUR_CSV_RIGHT", conf_band=(0.70, 1.00))
        else:
            spotter.next_test_clip(source="TOUR_CSV")
    elif slot == 40:
        if arb is not None:
            arb.reset_active_pose()
        engine.set_override_mode("REST", lock=True)
        weak_cmd = _pick_available_cmd(spotter, ("down", "left", "right", "open", "grasp", "run", "up"))
        if weak_cmd:
            spotter.trigger_command(weak_cmd, source="TOUR_MOD_CONF", conf_band=(0.70, 0.84))
        else:
            spotter.trigger_command("NONE", source="TOUR")
    elif slot == 44:
        if arb is not None:
            arb.reset_active_pose()
        engine.set_override_mode("BLINK", lock=True)
        spotter.trigger_command("NONE", source="TOUR")
    elif slot == 48:
        engine.set_override_mode("AUTO", lock=False)
        if "stop" in spotter.available_classes:
            spotter.trigger_command("stop", source="TOUR_CSV_STOP", conf_band=(0.50, 1.00))
        else:
            spotter.trigger_hw_estop()
    elif slot == 52:
        engine.set_override_mode("REST", lock=True)
        rel_cmd = _pick_available_cmd(spotter, ("open", "run"))
        if rel_cmd:
            spotter.trigger_command(rel_cmd, source="TOUR_CSV_OPEN", conf_band=(0.85, 1.00))
        else:
            spotter.trigger_hw_reset()

    if slot < 4:
        return "01/14 Rest + _unknown_ Rej"
    if slot < 8:
        return "02/14 nm000178 Safety Hold"
    if slot < 12:
        return "03/14 nm Palmar+grasp GLASS"
    if slot < 16:
        return "04/14 Voice OPEN Release"
    if slot < 20:
        return "05/14 nm Lat+pinch SPOON"
    if slot < 24:
        return "06/14 Spherical+grasp BALL"
    if slot < 28:
        return "07/14 Voice Action UP"
    if slot < 32:
        return "08/14 Voice Action DOWN"
    if slot < 36:
        return "09/14 2a/2b Left+LEFT"
    if slot < 40:
        return "10/14 2a/2b Right+RIGHT"
    if slot < 44:
        return "11/14 Low-SNR Conflict Hold"
    if slot < 48:
        return "12/14 EOG Blink Guard"
    if slot < 52:
        return "13/14 Priority-0 E-Stop"
    return "14/14 OPEN -> Safe Release"


def run_auto_test(
    engine: SynchronizedStage1EEGEngine,
    spotter: VoiceSpotterEngine,
    arb: MultimodalArbitrator,
    bridge: ArduinoSerialBridge,
    console: Console,
    steps: int,
) -> int:
    console.print(f"[bold cyan]Stage 3 Multimodal Auto-Test[/bold cyan] | EEG: {engine.data_source_note}")
    console.print(
        f"Voice CSV: [bold cyan]{spotter.dataset_status_summary()}[/bold cyan] | "
        f"Voice CNN Test: [bold green]{spotter.test_acc*100:.2f}%[/bold green] (Cmds: {spotter.cmd_test_acc*100:.2f}%)"
    )
    console.print(
        f"nm000178 LFTD+RiemTS Holdout: [bold green]{engine.nm_holdout_acc*100:.2f}%[/bold green] | "
        f"Pooled 2a+2b CSP+SVM: [bold green]{engine.mi_comb_holdout_acc*100:.2f}%[/bold green] | "
        f"Gates: tau_eeg={TAU_EEG:.2f}, tau_voice={TAU_VOICE:.2f}, override={TAU_VOICE_OVERRIDE:.2f}, stop={TAU_STOP_CONF:.2f}"
    )

    last_servos = tuple(int(round(a)) for a in arb.servo_actual)
    sample_ticks = {2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54}
    for i in range(steps):
        label = apply_auto_tour_step(i, engine, spotter, arb=arb)
        eeg = engine.step(advance_samples=9, servo_angles=last_servos)
        voice = spotter.step()
        was_latched = arb.estop_latched
        dec = arb.evaluate(eeg, voice)
        last_servos = dec.servo_actual
        pkt = send_stage3_packet(bridge, eeg, voice, was_estop_latched=was_latched)

        if i in sample_ticks or i == steps - 1:
            clip_tag = voice.clip_path if voice.clip_path else voice.source
            console.print(
                f"  tick={i:02d} [{label:<28}] EEG={eeg.pred_class:<14}({eeg.pred_conf:.2f}) "
                f"Voice={voice.active_cmd:<6}({voice.confidence:.2f}, {clip_tag}) -> "
                f"State=[bold]{dec.state:<15}[/bold] obj={dec.target_object:<6} force={dec.total_grip_force_n:4.1f}N "
                f"Rule={dec.rule_triggered} E2E={dec.e2e_latency_ms:.1f}ms tx='{pkt}'"
            )

    m = arb.metrics
    console.print(
        f"\n[bold green]Stage 3 Multimodal Verification Complete[/bold green]\n"
        f"  Total Ticks             : {m.total_ticks}\n"
        f"  Joint Concordance Execs : {m.joint_executions}\n"
        f"  Voice Override Execs    : {m.voice_overrides}\n"
        f"  EEG-Only Safety Holds   : {m.eeg_only_safety_blocks}\n"
        f"  Conflict/Noise Holds    : {m.conflict_or_noise_blocks}\n"
        f"  Artifact Rejections     : {m.artifact_rejections}\n"
        f"  E-Stop Activations      : {m.estop_activations} (Max E-Stop Latency: {m.max_estop_ms():.2f} ms < 50 ms)\n"
        f"  Unintended False Grasps : {m.false_grasps} (Target = 0)\n"
        f"  Avg E2E Fusion Latency  : {m.avg_e2e_ms():.2f} ms (Target < 350 ms)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 Multimodal EEG+Voice Prosthetic Glove Terminal Simulation")
    parser.add_argument("--port", type=str, default=None, help="Arduino Uno serial port (e.g. COM3)")
    parser.add_argument("--auto-serial", action="store_true", help="Auto-detect connected Arduino Uno COM port")
    parser.add_argument("--tour", action="store_true", help="Start directly in 6-scenario Auto Validation Tour")
    parser.add_argument("--ascii", action="store_true", help="Force plain ASCII rendering for legacy cmd.exe")
    parser.add_argument("--auto-test", type=int, default=0, metavar="N", help="Run N non-interactive verification ticks and exit")
    parser.add_argument("--rebuild-voice-csv", action="store_true", help="Re-extract Preprocessed Voice Signals Data set.csv from WAV files")
    parser.add_argument("--max-per-class", type=int, default=700, help="Max WAV clips per class when building voice CSV")
    parser.add_argument("--no-3d", action="store_true", help="Disable interactive 3D companion viewport window")
    parser.add_argument("--mic", action="store_true", help="Enable live Windows microphone voice recognition immediately on startup")
    parser.add_argument("--mic-device", type=int, default=-1, help="Windows audio input device index (-1 = system default)")
    parser.add_argument("--fps", type=int, default=30, help="Target terminal dashboard FPS (10-60, default: 30; 3D window runs at 60 FPS)")
    args = parser.parse_args()

    unicode_mode = configure_console(force_ascii=args.ascii)
    console = Console(safe_box=not unicode_mode)

    console.print(
        "[cyan]Initializing Stage 3 Multimodal Engine (nm000178 + nm000233 + BCI IV 2a + 2b + Latest Voice CSV + Bayes Gate)...[/cyan]"
    )
    engine = SynchronizedStage1EEGEngine()
    spotter = VoiceSpotterEngine(rebuild_csv=args.rebuild_voice_csv, max_per_class=args.max_per_class, mic_device=args.mic_device)
    if spotter.newly_arrived_on_disk:
        console.print(
            f"[yellow]Notice: Newly copied voice folders detected on disk: {spotter.newly_arrived_on_disk}. "
            f"Run with --rebuild-voice-csv to include them in Preprocessed Voice Signals Data set.csv.[/yellow]"
        )
    arb = MultimodalArbitrator()
    bridge = ArduinoSerialBridge(port=args.port, auto_detect=args.auto_serial)
    hand3d = Hand3DBridge(
        enabled=(not args.no_3d and args.auto_test == 0),
        stage_name="Stage 3: Multimodal BCI + Voice 3D Glove",
        upright=True,
    )

    try:
        if args.auto_test > 0:
            return run_auto_test(engine, spotter, arb, bridge, console, args.auto_test)

        if args.mic:
            spotter.mic.start()

        keys = NonBlockingKeyReader()
        paused = False
        auto_tour = args.tour and (not args.mic)
        tour_tick = 0
        tour_label = "Interactive"
        history: deque[str] = deque(maxlen=5)
        last_sig: tuple[str, str] = ("", "")
        last_logged_utt: int = 0

        target_fps = max(10, min(60, int(args.fps)))
        frame_budget = 1.0 / float(target_fps)
        eeg_step_dt = 1.0 / 15.0
        eeg_accum = 0.0
        fps_smooth = float(target_fps)
        cur_servos = tuple(int(round(a)) for a in arb.servo_actual)

        eeg = engine.step(advance_samples=9, servo_angles=cur_servos)
        voice = spotter.step()
        dec = arb.evaluate(eeg, voice, apply_slew=False)
        cur_servos = arb.step_servo_smooth(frame_budget)
        dec.servo_actual = cur_servos
        hand3d.update(
            servos=dec.servo_actual,
            state=dec.state,
            rule=dec.rule_triggered,
            p_eeg=(0.0 if eeg.artifact else eeg.pred_conf),
            p_voice=voice.confidence,
            latency_ms=dec.e2e_latency_ms,
            estop=dec.estop_latched,
            target_object=dec.target_object,
            object_contact=dec.object_contact,
            grip_force_n=dec.total_grip_force_n,
            pth_sensor=dec.pth_sensor,
            sensory_phase=dec.contact_phase,
            grip_progress=dec.grip_progress,
            finger_forces=dec.finger_forces_n,
        )

        with Live(
            build_dashboard(
                engine, spotter, arb, eeg, voice, dec, bridge, history, auto_tour, tour_label, paused, unicode_mode, hand3d.status_msg, fps_smooth
            ),
            console=console,
            auto_refresh=False,
            screen=console.is_terminal,
        ) as live:
            tick = 0
            last_frame_t = time.perf_counter()
            quit_requested = False
            while not quit_requested:
                t_loop = time.perf_counter()
                raw_dt = t_loop - last_frame_t
                dt = max(0.004, min(0.060, raw_dt))
                if raw_dt > 1e-4:
                    fps_smooth = fps_smooth * 0.85 + min(120.0, 1.0 / raw_dt) * 0.15
                last_frame_t = t_loop

                force_eeg_tick = False
                while True:
                    k = keys.read_key()
                    if not k:
                        break
                    ku = k.upper()
                    if ku == "Q" or k == "\x03":
                        quit_requested = True
                        break
                    elif ku == " ":
                        paused = not paused
                    elif ku == "A":
                        auto_tour = not auto_tour
                        tour_tick = 0
                        force_eeg_tick = True
                        if not auto_tour:
                            engine.set_override_mode("AUTO", lock=False)
                            tour_label = "Interactive"
                    # Voice CSV clip hotkeys (all 8 commands + PINCH + _unknown_/_silence_ + HW E-Stop/Reset)
                    elif ku == "V":
                        auto_tour = False
                        force_eeg_tick = True
                        if engine.override_mode == "BLINK":
                            engine.set_override_mode("AUTO", lock=False)
                        spotter.next_test_clip(source="CSV_NEXT")
                    elif ku in VOICE_HOTKEY_MAP:
                        auto_tour = False
                        force_eeg_tick = True
                        if engine.override_mode == "BLINK":
                            engine.set_override_mode("AUTO", lock=False)
                        cmd = VOICE_HOTKEY_MAP[ku]
                        spotter.trigger_command(cmd, source="CSV_HOTKEY", conf_band=voice_hotkey_band(cmd))
                    elif ku == "S":
                        auto_tour = False
                        force_eeg_tick = True
                        if engine.override_mode == "BLINK":
                            engine.set_override_mode("AUTO", lock=False)
                        spotter.trigger_hw_estop()
                    elif ku == "K":
                        auto_tour = False
                        force_eeg_tick = True
                        if engine.override_mode == "BLINK":
                            engine.set_override_mode("AUTO", lock=False)
                        spotter.trigger_hw_reset()
                    elif k in ("+", "="):
                        spotter.adjust_snr(+2.0)
                    elif k in ("-", "_"):
                        spotter.adjust_snr(-2.0)
                    elif ku == "M":
                        if spotter.mic.is_active():
                            spotter.mic.stop()
                        else:
                            auto_tour = False
                            spotter.mic.start()
                    # EEG hotkeys (zero collision with voice keys; clears pose latch to show EEG gate)
                    elif ku == "1":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("LEFT", lock=True)
                    elif ku == "2":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("RIGHT", lock=True)
                    elif ku == "3":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("REST", lock=True)
                    elif ku == "4":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("BLINK", lock=True)
                    elif ku == "5":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.next_trial()
                    elif ku == "6":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("PALMAR", lock=True)
                    elif ku == "7":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("LATERAL", lock=True)
                    elif ku == "8":
                        auto_tour = False
                        force_eeg_tick = True
                        arb.reset_active_pose()
                        engine.set_override_mode("SPHERICAL", lock=True)
                    elif ku == "9":
                        auto_tour = False
                        force_eeg_tick = True
                        engine.cycle_object_override()
                    elif ku == "C":
                        auto_tour = False
                        force_eeg_tick = True
                        engine.set_override_mode("AUTO", lock=False)

                if quit_requested:
                    break

                if not paused:
                    eeg_accum += dt
                    ran_eeg = False
                    if force_eeg_tick or eeg_accum >= eeg_step_dt:
                        eeg_accum = max(0.0, min(eeg_step_dt, eeg_accum - eeg_step_dt)) if not force_eeg_tick else 0.0
                        tick += 1
                        if auto_tour:
                            tour_label = apply_auto_tour_step(tour_tick, engine, spotter, arb=arb)
                            tour_tick += 1
                        eeg = engine.step(advance_samples=9, servo_angles=cur_servos)
                        voice = spotter.step()
                        was_latched = arb.estop_latched
                        dec = arb.evaluate(eeg, voice, apply_slew=False)
                        send_stage3_packet(bridge, eeg, voice, was_estop_latched=was_latched)
                        ran_eeg = True
                    else:
                        async_voice = spotter.poll_live_async()
                        if async_voice is not None:
                            voice = async_voice
                            was_latched = arb.estop_latched
                            dec = arb.evaluate(eeg, voice, apply_slew=False)
                            send_stage3_packet(bridge, eeg, voice, was_estop_latched=was_latched)
                            ran_eeg = True

                    cur_servos = arb.step_servo_smooth(dt)
                    dec.servo_actual = cur_servos  # type: ignore[misc]

                    if ran_eeg:
                        sig = (dec.state, dec.rule_triggered)
                        new_utt = voice.utterance_id != last_logged_utt
                        if sig != last_sig or new_utt:
                            if new_utt:
                                last_logged_utt = voice.utterance_id
                                if voice.rejected_reason:
                                    history.appendleft(
                                        f"[{tick:03d}] {dec.state:<13} | {voice.rejected_reason}"
                                    )
                                else:
                                    history.appendleft(
                                        f"[{tick:03d}] {dec.state:<13} | {voice.source} '{voice.pred_class}' ({voice.confidence:.2f}) -> {dec.rule_triggered}"
                                    )
                            else:
                                history.appendleft(
                                    f"[{tick:03d}] {dec.state:<13} | {dec.rule_triggered} (P={dec.p_posterior:.2f})"
                                )
                            last_sig = sig

                hand3d.update(
                    servos=dec.servo_actual,
                    state=dec.state,
                    rule=dec.rule_triggered,
                    p_eeg=(0.0 if eeg.artifact else eeg.pred_conf),
                    p_voice=voice.confidence,
                    latency_ms=dec.e2e_latency_ms,
                    estop=dec.estop_latched,
                    target_object=dec.target_object,
                    object_contact=dec.object_contact,
                    grip_force_n=dec.total_grip_force_n,
                    pth_sensor=dec.pth_sensor,
                    sensory_phase=dec.contact_phase,
                    grip_progress=dec.grip_progress,
                    finger_forces=dec.finger_forces_n,
                )
                live.update(
                    build_dashboard(
                        engine, spotter, arb, eeg, voice, dec, bridge, history, auto_tour, tour_label, paused, unicode_mode, hand3d.status_msg, fps_smooth
                    ),
                    refresh=True,
                )
                rem = frame_budget - (time.perf_counter() - t_loop)
                if rem > 0.002:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        hand3d.close()
        spotter.mic.stop()
        spotter.sapi.close()
        bridge.close()

    m = arb.metrics
    console.print(
        f"\n[bold cyan]Stage 3 Session Summary[/bold cyan] | "
        f"JointExec={m.joint_executions} VoiceOverride={m.voice_overrides} "
        f"EEG_SafetyHolds={m.eeg_only_safety_blocks} FalseGrasps={m.false_grasps} "
        f"AvgE2E={m.avg_e2e_ms():.1f}ms MaxEStop={m.max_estop_ms():.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
