#!/usr/bin/env python3
"""SG90 在兩個角度間來回擺動。

用法:
  python servo_swing.py 10 30
  python servo_swing.py 10 30 --delay 0.5
"""

from __future__ import annotations

import argparse
import threading
import time

import RPi.GPIO as GPIO

SERVO_PIN = 12  # BOARD
PWM_FREQ = 50   # Hz → 週期 20ms
# 0°～180° 對應約 0.5ms～2.5ms
DC_MIN = 2.5
DC_MAX = 12.5
SWITCH_ON_ANGLE = 180.0
SWITCH_OFF_ANGLE = 0.0
# 只在點選時送脈衝，到位後停訊號，避免軟體 PWM 讓 SG90 一直抖
PULSE_HOLD_S = 0.5


def angle_to_duty(angle: float) -> float:
    angle = max(0.0, min(180.0, angle))
    return DC_MIN + (angle / 180.0) * (DC_MAX - DC_MIN)


def parse_args():
    p = argparse.ArgumentParser(description="SG90 角度區間來回擺動")
    p.add_argument("min_angle", type=float, help="最小角度 (0～180)")
    p.add_argument("max_angle", type=float, help="最大角度 (0～180)")
    p.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="每個端點停留秒數 (預設 1.0)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    lo, hi = args.min_angle, args.max_angle
    if lo > hi:
        lo, hi = hi, lo
    if not (0 <= lo <= 180 and 0 <= hi <= 180):
        raise SystemExit("角度須在 0～180 之間")
    if args.delay <= 0:
        raise SystemExit("--delay 須為正數")

    dc_lo = angle_to_duty(lo)
    dc_hi = angle_to_duty(hi)

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(SERVO_PIN, GPIO.OUT)
    pwm = GPIO.PWM(SERVO_PIN, PWM_FREQ)
    pwm.start(dc_lo)

    print(f"擺動 {lo}° ↔ {hi}°，端點停留 {args.delay}s（Ctrl+C 結束）")
    try:
        while True:
            pwm.ChangeDutyCycle(dc_lo)
            time.sleep(args.delay)
            pwm.ChangeDutyCycle(dc_hi)
            time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\n結束")
    finally:
        # 先 stop 並刪除 PWM，再 cleanup；否則 cleanup 關掉 chip 後
        # PWM.__del__ 再 stop 會噴 TypeError (lgpio _chip is None)
        try:
            pwm.stop()
        except Exception:
            pass
        del pwm
        GPIO.cleanup()


class ServoSwitch:
    """Single on/off control: on = 180°, off = 0°.

    PWM is sent only while a click is moving the horn, then the pin is held low.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pwm = None
        self._pwm_running = False
        self._on = False
        self._ready = False
        self._error = None

    def start(self) -> None:
        with self._lock:
            if self._ready:
                return
            try:
                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BOARD)
                GPIO.setup(SERVO_PIN, GPIO.OUT)
                GPIO.output(SERVO_PIN, GPIO.LOW)
                self._pwm = GPIO.PWM(SERVO_PIN, PWM_FREQ)
                self._pwm_running = False
                self._on = False
                self._ready = True
                self._error = None
            except Exception as exc:
                self._error = str(exc)
                self._ready = False

    def set_on(self, on: bool) -> dict:
        with self._lock:
            self._require_ready()
            self._pulse_locked(bool(on))
            self._on = bool(on)
            return self._status_locked()

    def toggle(self) -> dict:
        with self._lock:
            self._require_ready()
            on = not self._on
            self._pulse_locked(on)
            self._on = on
            return self._status_locked()

    def _require_ready(self) -> None:
        if not self._ready or self._pwm is None:
            raise RuntimeError(self._error or "servo GPIO is not ready")

    def _pulse_locked(self, on: bool) -> None:
        duty = angle_to_duty(SWITCH_ON_ANGLE if on else SWITCH_OFF_ANGLE)
        if self._pwm_running:
            self._pwm.ChangeDutyCycle(duty)
        else:
            self._pwm.start(duty)
            self._pwm_running = True
        time.sleep(PULSE_HOLD_S)
        self._silence_locked()

    def _silence_locked(self) -> None:
        pwm = self._pwm
        if pwm is not None and self._pwm_running:
            try:
                pwm.ChangeDutyCycle(0)
            except Exception:
                pass
            try:
                pwm.stop()
            except Exception:
                pass
            self._pwm_running = False
        try:
            GPIO.output(SERVO_PIN, GPIO.LOW)
        except Exception:
            pass

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def close(self) -> None:
        with self._lock:
            self._silence_locked()
            pwm = self._pwm
            self._pwm = None
            self._ready = False
            if pwm is None:
                return
            try:
                del pwm
            except Exception:
                pass
            try:
                GPIO.cleanup(SERVO_PIN)
            except Exception:
                pass

    def _status_locked(self) -> dict:
        angle = SWITCH_ON_ANGLE if self._on else SWITCH_OFF_ANGLE
        return {
            "on": self._on,
            "angle": int(angle),
            "pin": SERVO_PIN,
            "ready": self._ready,
            "error": self._error,
        }


if __name__ == "__main__":
    main()
