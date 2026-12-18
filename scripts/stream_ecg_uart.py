#!/usr/bin/env python3
"""Stream continuous 360 Hz MIT-BIH ECG (or synthetic ECG) over USB-VCP UART to STM32N6570-DK.

Protocol (115200 8N1 on /dev/ttyACM0):
  S:<float_mv>\n   -> feeds one raw 360 Hz ECG sample to on-board 0.5-40 Hz DSP + Pan-Tompkins + NPU
  CMD:DEMO\n       -> switch board back to embedded unseen Test replay
  CMD:RESET\n      -> reset board counters & trace
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
from pathlib import Path

import numpy as np
import wfdb

try:
    import serial  # type: ignore
except ImportError:
    serial = None

DATA_DIR = Path("data/mit-bih-arrhythmia-database-1.0.0")


def generate_synthetic_ecg(seconds: float = 20.0, fs: int = 360) -> np.ndarray:
    """Generate a clean synthetic QRS-like waveform for hardware pipeline smoke tests."""
    n = int(seconds * fs)
    t = np.arange(n) / float(fs)
    sig = 0.03 * np.sin(2.0 * np.pi * 0.25 * t)
    beat_times = np.arange(0.5, seconds - 0.5, 0.8)
    for idx, bt in enumerate(beat_times):
        # Inject an early premature beat every 6th cycle
        t0 = bt - 0.25 if (idx > 0 and idx % 6 == 0) else bt
        sig += 1.4 * np.exp(-0.5 * ((t - t0) / 0.015) ** 2)
        sig -= 0.3 * np.exp(-0.5 * ((t - (t0 + 0.035)) / 0.012) ** 2)
        sig += 0.25 * np.exp(-0.5 * ((t - (t0 + 0.22)) / 0.045) ** 2)
    return sig.astype(np.float32)


class _PosixSerial:
    """Minimal POSIX termios serial wrapper used when pyserial is unavailable."""

    def __init__(self, port: str, baud: int) -> None:
        baud_map = {
            9600: termios.B9600,
            115200: termios.B115200,
            230400: termios.B230400,
            460800: termios.B460800,
            921600: termios.B921600,
        }
        if baud not in baud_map:
            raise ValueError(f"Unsupported baud rate without pyserial: {baud}")
        self._fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attrs = termios.tcgetattr(self._fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[4] = baud_map[baud]
        attrs[5] = baud_map[baud]
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)
        self._rx_buf = bytearray()

    def __enter__(self) -> "_PosixSerial":
        return self

    def __exit__(self, *args: object) -> None:
        os.close(self._fd)

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            try:
                n = os.write(self._fd, view[sent:])
                sent += n
            except BlockingIOError:
                select.select([], [self._fd], [], 0.05)

    def _poll_rx(self, timeout_s: float = 0.0) -> None:
        r, _, _ = select.select([self._fd], [], [], timeout_s)
        while r:
            try:
                chunk = os.read(self._fd, 4096)
                if not chunk:
                    break
                self._rx_buf.extend(chunk)
            except BlockingIOError:
                break
            r, _, _ = select.select([self._fd], [], [], 0.0)

    @property
    def in_waiting(self) -> int:
        self._poll_rx(0.0)
        return len(self._rx_buf)

    def readline(self) -> bytes:
        nl = self._rx_buf.find(b"\n")
        if nl < 0:
            self._poll_rx(0.05)
            nl = self._rx_buf.find(b"\n")
        if nl < 0:
            return b""
        line = bytes(self._rx_buf[: nl + 1])
        del self._rx_buf[: nl + 1]
        return line


def _open_port(port: str, baud: int):
    if serial is not None:
        return serial.Serial(port, baud, timeout=0.05)
    return _PosixSerial(port, baud)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream 360 Hz ECG samples to STM32N6570-DK over UART.")
    parser.add_argument("--port", default="/dev/ttyACM0", help="Serial port (default: /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--record", default="200", help="MIT-BIH record ID or 'synthetic' (default: 200)")
    parser.add_argument("--seconds", type=float, default=20.0, help="Seconds of audio/ECG to stream")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset inside record (s)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real-time 360 Hz)")
    args = parser.parse_args()

    fs = 360
    if args.record.lower() == "synthetic":
        samples = generate_synthetic_ecg(seconds=args.seconds, fs=fs)
        label = "synthetic"
    else:
        rec = wfdb.rdrecord(str(DATA_DIR / args.record))
        if "MLII" not in rec.sig_name:
            raise ValueError(f"Record {args.record} lacks MLII: {rec.sig_name}")
        idx = rec.sig_name.index("MLII")
        fs = int(rec.fs)
        s0 = int(args.start_sec * fs)
        s1 = min(len(rec.p_signal), s0 + int(args.seconds * fs))
        samples = rec.p_signal[s0:s1, idx].astype(np.float32)
        label = f"MIT-BIH {args.record} (MLII)"

    print(f"Streaming {len(samples)} samples ({len(samples)/fs:.1f}s) from {label} at {args.speed:.2f}x to {args.port}...")
    dt = 1.0 / (fs * max(args.speed, 0.1))

    with _open_port(args.port, args.baud) as ser:
        ser.write(b"CMD:RESET\n")
        t_next = time.perf_counter()
        for i, val in enumerate(samples):
            ser.write(f"S:{val:.4f}\n".encode("ascii"))
            if i % 36 == 0:
                while ser.in_waiting:
                    line = ser.readline().decode("utf-8", errors="replace").strip()
                    if line:
                        print(f"[STM32] {line}")
            t_next += dt
            sleep_s = t_next - time.perf_counter()
            if sleep_s > 0.001:
                time.sleep(sleep_s)

        # Drain any trailing NPU inference lines
        end_wait = time.perf_counter() + 1.0
        while time.perf_counter() < end_wait:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line:
                print(f"[STM32] {line}")
        ser.write(b"CMD:DEMO\n")
        print("Returned board to DEMO replay mode.")


if __name__ == "__main__":
    main()
