"""
Stage 2 Command Prompt Terminal Simulation:
Preprocessed Voice Command Recognition (`Preprocessed Voice Signals Data set.csv`)

Grounded directly in `Voice Signals Pre-Processed Data.ipynb`:
  - 8 Commands: up, down, left, right, grasp[yes], release[off], stop, run[go]
    + 2 Rejection classes: _unknown_, _silence_
  - Confidence gates: CONF = 0.85 (commands), STOP_CONF = 0.50 (emergency stop)
  - Trains on speaker-independent `train`/`val` splits and replays unseen `test` clips
    with optional SNR degradation and USB Serial UART streaming to Arduino Uno.

Usage (Command Prompt):
  python terminal_simulations\\02_voice_terminal_sim.py
  python terminal_simulations\\02_voice_terminal_sim.py --rebuild-voice-csv
  python terminal_simulations\\02_voice_terminal_sim.py --port COM3
  python terminal_simulations\\02_voice_terminal_sim.py --auto-test 24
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
    ACTIONABLE_VOICE_CMDS,
    POSE_TARGETS,
    TAU_STOP_CONF,
    TAU_VOICE,
    TAU_VOICE_OVERRIDE,
    VOICE_HOTKEY_MAP,
    ArduinoSerialBridge,
    Hand3DBridge,
    NonBlockingKeyReader,
    VoiceSpotterEngine,
    VoiceTickState,
    bar_meter,
    configure_console,
    render_3d_terminal_hand,
    voice_hotkey_band,
)


class StandaloneVoiceController:
    """Applies Stage 2 standalone gates (CONF = 0.85, STOP_CONF = 0.50) & <50ms E-Stop latch."""

    def __init__(self) -> None:
        self.estop_latched: bool = False
        self.pose_name: str = "REST"
        self.servo_actual = list(POSE_TARGETS["REST"])
        self.accepted_count: int = 0
        self.rejected_count: int = 0
        self.estop_count: int = 0
        self._last_utterance_id: int = 0
        self.history: deque[str] = deque(maxlen=6)

    def update(self, v: VoiceTickState, tick_num: int) -> tuple[str, tuple[int, int, int, int, int], str]:
        cmd = v.active_cmd
        conf = v.confidence
        reason = v.rejected_reason
        is_new = v.utterance_id > 0 and v.utterance_id != self._last_utterance_id
        if is_new:
            self._last_utterance_id = v.utterance_id

        if cmd == "STOP" and conf >= TAU_STOP_CONF:
            if not self.estop_latched:
                self.estop_count += 1
            if is_new:
                msg = f"[{tick_num:03d}] E-STOP LATCHED ({v.infer_ms:.1f}ms, P={conf:.2f}>={TAU_STOP_CONF:.2f}) [{v.clip_path}]"
                self.history.appendleft(msg)
            self.estop_latched = True
            self.pose_name = "HALTED"
        elif (cmd == "RESET" and conf >= TAU_VOICE_OVERRIDE) or (
            self.estop_latched and cmd in ("RUN", "RELEASE", "GO", "OPEN") and conf >= TAU_VOICE
        ):
            if is_new:
                self.accepted_count += 1
                msg = f"[{tick_num:03d}] {cmd} -> E-Stop Cleared, Hand OPENED (P={conf:.2f}) [{v.clip_path}]"
                self.history.appendleft(msg)
            self.estop_latched = False
            self.pose_name = "OPEN"
        elif self.estop_latched:
            if is_new and (cmd != "NONE" or reason):
                self.rejected_count += 1
                msg = f"[{tick_num:03d}] BLOCKED BY E-STOP: {cmd} (Open [O]/Go [G]/Reset [K] required)"
                self.history.appendleft(msg)
        elif reason:
            if is_new:
                self.rejected_count += 1
                msg = f"[{tick_num:03d}] REJECTED: {reason} [{v.clip_path}]"
                self.history.appendleft(msg)
        elif cmd in ACTIONABLE_VOICE_CMDS:
            eff_cmd = "OPEN" if cmd in ("RUN", "GO", "OPEN", "RELEASE", "RESET") else cmd
            if conf >= TAU_VOICE_OVERRIDE:
                if is_new:
                    self.accepted_count += 1
                    msg = f"[{tick_num:03d}] ACCEPTED: {eff_cmd} (P={conf:.2f}>={TAU_VOICE_OVERRIDE:.2f}) [{v.clip_path}]"
                    self.history.appendleft(msg)
                self.pose_name = eff_cmd
            else:
                reason = f"STANDALONE_LOW_CONF ({v.pred_class} {conf:.2f} < {TAU_VOICE_OVERRIDE:.2f})"
                if is_new:
                    self.rejected_count += 1
                    msg = f"[{tick_num:03d}] REJECTED: {reason} [{v.clip_path}]"
                    self.history.appendleft(msg)

        target = (
            tuple(int(round(a)) for a in self.servo_actual)
            if self.estop_latched
            else POSE_TARGETS.get(self.pose_name, POSE_TARGETS["REST"])
        )
        if not self.estop_latched:
            for i in range(5):
                self.servo_actual[i] += (float(target[i]) - self.servo_actual[i]) * 0.55

        return (
            self.pose_name,
            tuple(int(round(a)) for a in self.servo_actual),
            reason,
        )


def build_dashboard(
    spotter: VoiceSpotterEngine,
    ctrl: StandaloneVoiceController,
    v: VoiceTickState,
    pose_name: str,
    servo_actual: tuple[int, int, int, int, int],
    gate_reason: str,
    serial_bridge: ArduinoSerialBridge,
    auto_stream: bool,
    unicode_mode: bool,
    hand3d_status: str = "",
) -> Layout:
    box_style = box.ROUNDED if unicode_mode else box.ASCII

    hdr = Text()
    hdr.append("STAGE 2: PREPROCESSED VOICE TERMINAL SIM ", style="bold magenta")
    estop_tag = (
        "E-STOP LATCHED"
        if ctrl.estop_latched
        else (
            "MIC MUTED"
            if spotter.mic.status == "MIC_MUTED"
            else ("LIVE MIC" if spotter.mic.is_active() else ("AUTO-STREAM" if auto_stream else "ARMED"))
        )
    )
    hdr_col = (
        "bold red"
        if (ctrl.estop_latched or spotter.mic.status == "MIC_MUTED")
        else ("bold cyan" if spotter.mic.is_active() else "bold green")
    )
    hdr.append(f"[{estop_tag}] ", style=hdr_col)
    hdr.append(
        f"| CSV Clips:{spotter.total_clips} TestAcc:{spotter.test_acc*100:.1f}% "
        f"HiConf:{spotter.hi_conf_acc*100:.1f}% FT:{spotter.false_trigger_rate*100:.1f}% | "
        f"SNR:{v.snr_db:4.1f}dB | Acc:{ctrl.accepted_count} Rej:{ctrl.rejected_count}",
        style="white",
    )
    header = Panel(hdr, box=box_style, border_style="magenta")

    # Left: Real 13-Band Denoised Log-Mel Profile & Classifier Softmax
    mfcc_tbl = Table.grid(expand=True, padding=(0, 1))
    mfcc_tbl.add_column(width=14, style="bold")
    mfcc_tbl.add_column(ratio=1)
    mfcc_tbl.add_column(width=12, justify="right")

    for i in range(0, 13, 2):
        b1 = float(v.mfcc_bands[i])
        label = f"Mel B{i+1:02d}/B{min(13, i+2):02d}"
        b_avg = b1 if i == 12 else 0.5 * (b1 + float(v.mfcc_bands[i + 1]))
        col = "bright_red" if (v.active_cmd == "STOP") else ("bright_green" if v.vad_active else "dim cyan")
        mfcc_tbl.add_row(Text(label, style="cyan"), Text(bar_meter(b_avg, 26, unicode_mode), style=col), f"{b_avg:.2f}")

    mfcc_tbl.add_row(
        Text("CSV Clip", style="bold white"),
        Text(f"{v.clip_path or '(press Space or command key)'}", style="white"),
        Text(f"Denoise x{v.noise_reduction_ratio:.2f}", style="dim cyan"),
    )
    vad_col = "bold green" if (v.active_cmd != "NONE" and not gate_reason) else ("bold red" if v.active_cmd == "STOP" or gate_reason else "dim white")
    mfcc_tbl.add_row(
        Text("True -> Pred", style="bold white"),
        Text(f"true={v.true_class or '-'} -> pred={v.pred_class or '-'} ({v.source})", style=vad_col),
        f"{v.infer_ms:4.1f} ms",
    )
    mfcc_tbl.add_row(
        Text("Top-3 Probs", style="bold white"),
        Text(v.top3_probs or "(idle)", style="dim white"),
        f"{v.confidence*100:5.1f}%",
    )
    if gate_reason:
        gate_msg = gate_reason
    elif v.active_cmd != "NONE":
        gate_msg = f"PASSED ({v.active_cmd} >= {TAU_STOP_CONF if v.active_cmd == 'STOP' else TAU_VOICE_OVERRIDE:.2f})"
    elif spotter.mic.status == "MIC_MUTED":
        gate_msg = spotter.mic.status_summary()
    elif spotter.mic.is_active():
        gate_msg = "MIC READY | Say: UP DOWN LEFT RIGHT GRASP OPEN(rel) STOP GO"
    else:
        gate_msg = "IDLE"
    gate_err = bool(gate_reason) or spotter.mic.status == "MIC_MUTED"
    mfcc_tbl.add_row(Text("Safety Gate", style="bold white"), Text(gate_msg, style="bold red" if gate_err else "bold green"), "")
    mfcc_panel = Panel(mfcc_tbl, title="Preprocessed Voice MFCC/Mel Pipeline (CONF=0.85, STOP=0.50)", box=box_style, border_style="blue")

    hist_txt = spotter.dataset_status_summary() + "\n" + "-" * 68 + "\n"
    hist_txt += "\n".join(ctrl.history) if ctrl.history else "(No utterances yet — press Space for next unseen test clip)"
    log_panel = Panel(hist_txt, title="CSV Dataset Coverage & Utterance Log", box=box_style, border_style="green")

    hand_3d = render_3d_terminal_hand(
        servo_actual,
        pose_name,
        unicode_mode=unicode_mode,
        azim_deg=32.0,
        elev_deg=16.0,
    )
    mic_note = spotter.mic.status_summary()
    right_txt = Text.assemble(
        hand_3d,
        ("\n\n", ""),
        ("Glove Pose   : ", "bold white"),
        (f"{pose_name}\n", "bold magenta"),
        ("3D Viewport  : ", "bold white"),
        (f"{hand3d_status or 'Embedded 3D + Tk Orbit'}\n", "dim cyan"),
        ("Live Mic     : ", "bold white"),
        (f"{mic_note}\n", "bold cyan" if spotter.mic.is_active() else "white"),
        ("Uno UART     : ", "bold white"),
        (f"{serial_bridge.status_msg}\n", "white"),
        ("Last TX Line : ", "bold white"),
        (f"{serial_bridge.last_tx or '(none)'}", "green"),
    )
    right_panel = Panel(right_txt, title="Voice-Controlled 3D Prosthetic Glove & Uno UART", box=box_style, border_style="yellow")

    footer_txt = (
        "[M] Live Mic (Say: up/down/left/right/grasp/open/stop/go) | "
        "[Space] Clip [A] Auto [Y]grasp [P]pinch [W]up [D]down [L]left [E]right [O]open [G]go [X]stop [U]_unk_ | [S] E-Stop [K] Reset [+/-] SNR [Q] Quit"
    )
    footer = Panel(Text(footer_txt, style="bold white"), box=box_style, border_style="dim")

    left_col = Layout()
    left_col.split_column(Layout(mfcc_panel, ratio=3), Layout(log_panel, ratio=2))
    body = Layout()
    body.split_row(Layout(left_col, ratio=11), Layout(right_panel, ratio=9))
    root = Layout()
    root.split_column(Layout(header, size=3), body, Layout(footer, size=3))
    return root


def run_auto_test(
    spotter: VoiceSpotterEngine,
    ctrl: StandaloneVoiceController,
    serial_bridge: ArduinoSerialBridge,
    console: Console,
    steps: int,
) -> int:
    console.print(f"[bold magenta]Stage 2 Preprocessed Voice Auto-Test[/bold magenta] | {spotter.dataset_status_summary()}")
    console.print(
        f"Classifier on CSV -> Unseen Test Acc: [bold green]{spotter.test_acc*100:.2f}%[/bold green] | "
        f"Cmd Test Acc: [bold green]{spotter.cmd_test_acc*100:.2f}%[/bold green] | "
        f"Hi-Conf (>={TAU_VOICE_OVERRIDE:.2f}) Precision: [bold green]{spotter.hi_conf_acc*100:.2f}%[/bold green] | "
        f"False Trigger Rate: [bold yellow]{spotter.false_trigger_rate*100:.2f}%[/bold yellow]"
    )

    avail_cmds = [c for c in ("grasp", "open", "up", "down", "left", "right", "run") if c in spotter.available_classes]
    if not avail_cmds:
        avail_cmds = ["down"]

    for i in range(steps):
        if i < len(avail_cmds) * 2 and i % 2 == 0:
            cmd_sel = avail_cmds[i // 2]
            v = spotter.trigger_command(cmd_sel, source="CSV_TEST_CMD", conf_band=voice_hotkey_band(cmd_sel))
        elif i == len(avail_cmds) * 2:
            v = spotter.trigger_command("_unknown_", source="CSV_TEST_UNKNOWN")
        elif i == len(avail_cmds) * 2 + 2:
            # Degrade real unseen clip by forcing 8 dB workshop ambient noise
            v = spotter.trigger_command(avail_cmds[0], source="CSV_LOW_SNR_TEST", force_low_snr_db=8.0)
        elif i == steps - 5:
            if "stop" in spotter.available_classes:
                v = spotter.trigger_command("stop", source="CSV_TEST_STOP", conf_band=voice_hotkey_band("stop"))
            else:
                v = spotter.trigger_hw_estop()
        elif i == steps - 3:
            # Verify blocked command while E-Stop latched
            v = spotter.trigger_command(avail_cmds[0], source="CSV_BLOCKED_TEST")
        elif i == steps - 2:
            rel_cmd = "open" if "open" in spotter.available_classes else ("run" if "run" in spotter.available_classes else None)
            if rel_cmd:
                v = spotter.trigger_command(rel_cmd, source="CSV_TEST_RESET", conf_band=(0.85, 1.00))
            else:
                v = spotter.trigger_hw_reset()
        elif i % 3 == 0 and i < steps - 5:
            v = spotter.next_test_clip(source="CSV_STREAM")
        else:
            v = spotter.step()

        pose_name, _, reason = ctrl.update(v, i)
        pkt = serial_bridge.format_voice_packet(v)
        serial_bridge.send_line(pkt)
        if v.utterance_id and (i % 2 == 0 or i >= steps - 6):
            console.print(
                f"  tick={i:02d} src={v.source:<14} clip={v.clip_path:<28} "
                f"true={v.true_class:<9} pred={v.pred_class:<9} conf={v.confidence:.2f} "
                f"pose={pose_name:<8} gate='{reason or 'PASS'}' tx='{pkt}'"
            )

    console.print(
        f"\n[bold green]Stage 2 Auto-Test Complete[/bold green] | Accepted={ctrl.accepted_count} | "
        f"Rejected(Noise/LowConf/Unknown)={ctrl.rejected_count} | E-Stops={ctrl.estop_count}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Command Prompt Preprocessed Voice Modality Simulation")
    parser.add_argument("--port", type=str, default=None, help="Arduino Uno serial port (e.g. COM3)")
    parser.add_argument("--auto-serial", action="store_true", help="Auto-detect connected Arduino Uno COM port")
    parser.add_argument("--rebuild-voice-csv", action="store_true", help="Re-extract Preprocessed Voice Signals Data set.csv")
    parser.add_argument("--max-per-class", type=int, default=700, help="Clips per class when rebuilding CSV")
    parser.add_argument("--ascii", action="store_true", help="Force plain ASCII rendering for legacy cmd.exe")
    parser.add_argument("--auto-test", type=int, default=0, metavar="N", help="Run N non-interactive verification ticks and exit")
    parser.add_argument("--no-3d", action="store_true", help="Disable interactive 3D companion viewport window")
    parser.add_argument("--mic", action="store_true", help="Enable live Windows microphone voice recognition immediately on startup")
    parser.add_argument("--mic-device", type=int, default=-1, help="Windows audio input device index (-1 = system default)")
    args = parser.parse_args()

    unicode_mode = configure_console(force_ascii=args.ascii)
    console = Console(safe_box=not unicode_mode)

    console.print("[cyan]Loading `Preprocessed Voice Signals Data set.csv` and training MFCC+d1+d2 classifier...[/cyan]")
    spotter = VoiceSpotterEngine(rebuild_csv=args.rebuild_voice_csv, max_per_class=args.max_per_class, mic_device=args.mic_device)
    ctrl = StandaloneVoiceController()
    serial_bridge = ArduinoSerialBridge(port=args.port, auto_detect=args.auto_serial)
    hand3d = Hand3DBridge(
        enabled=(not args.no_3d and args.auto_test == 0),
        stage_name="Stage 2: Voice Spotter 3D Glove",
        upright=True,
    )

    try:
        if args.auto_test > 0:
            return run_auto_test(spotter, ctrl, serial_bridge, console, args.auto_test)

        if args.mic:
            spotter.mic.start()

        keys = NonBlockingKeyReader()
        tick = 0
        auto_stream = False
        v = spotter.step() if args.mic else spotter.next_test_clip(source="CSV_STREAM")
        pose_name, servos, gate_reason = ctrl.update(v, tick)
        hand3d.update(
            servos=servos,
            state=pose_name,
            rule=gate_reason or "VOICE_CMD_OK",
            p_voice=v.confidence,
            latency_ms=v.infer_ms,
            estop=ctrl.estop_latched,
        )

        with Live(
            build_dashboard(spotter, ctrl, v, pose_name, servos, gate_reason, serial_bridge, auto_stream, unicode_mode, hand3d.status_msg),
            console=console,
            refresh_per_second=15,
            screen=console.is_terminal,
        ) as live:
            while True:
                t_loop = time.perf_counter()
                tick += 1
                k = keys.read_key()
                triggered = False
                if k:
                    ku = k.upper()
                    if ku == "Q" or k == "\x03":
                        break
                    elif ku == " ":
                        v = spotter.next_test_clip(source="CSV_STEP")
                        triggered = True
                    elif ku == "A":
                        auto_stream = not auto_stream
                    elif ku in VOICE_HOTKEY_MAP:
                        cmd = VOICE_HOTKEY_MAP[ku]
                        v = spotter.trigger_command(cmd, source="CSV_TEST_KEY", conf_band=voice_hotkey_band(cmd))
                        triggered = True
                    elif ku == "S":
                        v = spotter.trigger_hw_estop()
                        triggered = True
                    elif ku == "K":
                        v = spotter.trigger_hw_reset()
                        triggered = True
                    elif k in ("+", "="):
                        spotter.adjust_snr(+2.0)
                    elif k in ("-", "_"):
                        spotter.adjust_snr(-2.0)
                    elif ku == "M":
                        if spotter.mic.is_active():
                            spotter.mic.stop()
                        else:
                            auto_stream = False
                            spotter.mic.start()

                if not triggered:
                    if auto_stream and tick % 10 == 0:
                        v = spotter.next_test_clip(source="CSV_AUTO")
                    else:
                        v = spotter.step()

                pose_name, servos, gate_reason = ctrl.update(v, tick)
                serial_bridge.send_line(serial_bridge.format_voice_packet(v))
                hand3d.update(
                    servos=servos,
                    state=pose_name,
                    rule=gate_reason or "VOICE_CMD_OK",
                    p_voice=v.confidence,
                    latency_ms=v.infer_ms,
                    estop=ctrl.estop_latched,
                )
                live.update(build_dashboard(spotter, ctrl, v, pose_name, servos, gate_reason, serial_bridge, auto_stream, unicode_mode, hand3d.status_msg))
                time.sleep(max(0.015, 0.065 - (time.perf_counter() - t_loop)))
    except KeyboardInterrupt:
        pass
    finally:
        hand3d.close()
        spotter.mic.stop()
        spotter.sapi.close()
        serial_bridge.close()

    console.print("\n[bold magenta]Stage 2 Preprocessed Voice Terminal Simulation exited cleanly.[/bold magenta]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
