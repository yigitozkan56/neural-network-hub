"""Pre-train all 10 NN.STUDIO base ONNX models locally and export to models/trained/."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from studio.nn_engine import NeuralEngine  # noqa: E402
from studio.onnx_codec import load_onnx_mlp, save_onnx_mlp  # noqa: E402
from studio.sandboxes import ChessSandbox, create_sandbox  # noqa: E402


TRAIN_SCHEDULE: Dict[str, Tuple[int, int, float, float]] = {
    # id: (steps, batch_size, lr_start, lr_end)
    "01": (750, 96, 0.0050, 0.0004),
    "02": (950, 96, 0.0040, 0.0003),
    "03": (900, 96, 0.0040, 0.0004),
    "04": (850, 96, 0.0050, 0.0004),
    "05": (850, 96, 0.0040, 0.0003),
    "06": (950, 96, 0.0025, 0.0002),
    "07": (1000, 96, 0.0040, 0.0004),
    "08": (700, 64, 0.0040, 0.0004),
    "09": (650, 64, 0.0035, 0.0003),
    "10": (850, 96, 0.0040, 0.0003),
}


def evaluate_model(model_id: str, engine: NeuralEngine, sb) -> str:
    if model_id == "01":
        survived = []
        for init_th in (-0.12, 0.12):
            x, xd, th, thd = 0.0, 0.0, init_th, 0.0
            cnt = 0
            for _ in range(300):
                act = float(np.tanh(engine.forward(np.array([x, xd, th, thd], dtype=np.float32), record=False)[0]))
                x, xd, th, thd, done = sb._physics_step(x, xd, th, thd, act)
                cnt += 1
                if done:
                    break
            survived.append(cnt)
        return f"ALIVE_STEPS={min(survived)}/300"

    if model_id == "02":
        px, pz = 0.0, 0.0
        py = sb.terrain_height(0.0, 0.0) + 0.92
        vx, vy, vz, spd = 0.0, 0.0, 0.0, 0.5
        pitch, roll, yaw = 0.12, -0.10, 0.0
        pv, rv, ph = 0.0, 0.0, 0.0
        alive = 0
        dist = 0.0
        for _ in range(300):
            gh = sb.terrain_height(px, pz)
            sx, sz = sb.terrain_grad(px, pz)
            yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw)) / math.pi
            lat_err = float(np.clip(pz / 3.0, -1.0, 1.0))
            inp = np.array(
                [math.sin(ph), math.cos(ph), py - gh, vy, vx, vz, pitch, roll, pv, rv, sx, sz, yaw_err, lat_err],
                dtype=np.float32,
            )
            out = engine.forward(inp, record=False)
            px, py, pz, vx, vy, vz, spd, pitch, roll, yaw, pv, rv, ph, dstep, done = sb._physics_step_3d(
                px, py, pz, vx, vy, vz, spd, pitch, roll, yaw, pv, rv, ph, out
            )
            alive += 1
            dist += dstep
            if done:
                break
        X_v, Y_v, _ = sb.generate_training_batch(256)
        pred = engine.forward(X_v, record=False)
        mse = float(np.mean((pred - Y_v) ** 2))
        return f"ALIVE_3D={alive}/300 DIST={dist:.2f}m MSE={mse:.4f}"

    if model_id == "04":
        cx, cy, ca, spd = 0.0, -0.62, 0.0, 0.45
        steps_ok = 0
        dist = 0.0
        for _ in range(250):
            rays = [d for _, d in sb.cast_rays(cx, cy, ca)]
            out = np.tanh(engine.forward(np.array(rays + [spd], dtype=np.float32), record=False))
            ca += float(out[0]) * 0.14
            spd = float(np.clip(0.2 + 0.35 * (out[1] + 1.0), 0.15, 0.95))
            cx += math.cos(ca) * spd * 0.04
            cy += math.sin(ca) * spd * 0.04
            if not sb._in_track(cx, cy):
                break
            steps_ok += 1
            dist += spd * 0.04
        return f"LAP_STEPS={steps_ok}/250 DIST={dist:.2f}"

    if model_id == "05":
        x, y, vx, vy, ang, ang_v = 0.25, 0.88, -0.05, 0.0, 0.08, 0.0
        landed = False
        for _ in range(220):
            out = np.tanh(engine.forward(np.array([x, y, vx, vy, ang, ang_v], dtype=np.float32), record=False))
            main = float(max(0.0, 0.5 * (out[0] + 1.0)))
            gimbal = float(out[1] - out[2])
            dt = 0.03
            vx += math.sin(ang) * main * 0.75 * dt
            vy += (-0.35 + math.cos(ang) * main * 0.75) * dt
            x += vx * dt
            y += vy * dt
            ang_v += gimbal * 0.8 * dt
            ang += ang_v * dt
            if y <= 0.02:
                landed = abs(x) < 0.25 and abs(vy) < 0.35
                break
        X_v, Y_v, _ = sb.generate_training_batch(256)
        pred = engine.forward(X_v, record=False)
        mse = float(np.mean((pred - Y_v) ** 2))
        return f"VAL_MSE={mse:.4f} LANDED={'YES' if landed else 'NO'} (X={x:+.2f},VY={vy:+.2f})"

    if model_id == "06":
        assert isinstance(sb, ChessSandbox)
        X_v, Y_v, _ = sb.generate_training_batch(256)
        pred = engine.forward(X_v, record=False)
        mse = float(np.mean((pred - Y_v) ** 2))
        sb._load_preset("start")
        e_start = float(engine.forward(sb.get_input(), record=False)[0])
        sb._load_preset("white_q")
        e_wq = float(engine.forward(sb.get_input(), record=False)[0])
        sb._load_preset("endgame")
        e_end = float(engine.forward(sb.get_input(), record=False)[0])
        return f"VAL_MSE={mse:.4f} START={e_start:.2f} +WQ={e_wq:.2f} END={e_end:.2f}"

    if model_id in ("03", "07", "08"):
        X_v, Y_v, _ = sb.generate_training_batch(320)
        logits = engine.forward(X_v, record=False)
        acc = float(np.mean(np.argmax(logits, axis=1) == Y_v.reshape(-1).astype(np.int64))) * 100.0
        return f"VAL_ACC={acc:.1f}%"

    if model_id == "09":
        X_v, Y_v, _ = sb.generate_training_batch(256)
        logits = engine.forward(X_v, record=False)
        sig = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        acc = float(np.mean((sig >= 0.5) == (Y_v >= 0.5))) * 100.0
        return f"BIT_ACC={acc:.1f}%"

    if model_id == "10":
        X_v, Y_v, _ = sb.generate_training_batch(256)
        pred = engine.forward(X_v, record=False)
        mae = float(np.mean(np.abs(pred - Y_v)))
        return f"VAL_MAE={mae:.4f}"

    X_v, Y_v, _ = sb.generate_training_batch(256)
    pred = engine.forward(X_v, record=False)
    mse = float(np.mean((pred - Y_v) ** 2))
    return f"VAL_MSE={mse:.4f}"


def main() -> int:
    _app = QApplication([])
    manifest = json.loads((_ROOT / "models.json").read_text(encoding="utf-8"))
    base_models = [m for m in manifest["models"] if not m.get("trained")]
    models_dir = _ROOT / "models"
    trained_dir = models_dir / "trained"
    trained_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"PRE-TRAINING {len(base_models)} MODELS ON LOCAL CPU...")
    for m in base_models:
        mid = m["id"]
        base_path = models_dir / m["filename"]
        model = load_onnx_mlp(base_path)
        engine = NeuralEngine(model)
        sb = create_sandbox(mid, model.in_dim, model.out_dim)

        before_metric = evaluate_model(mid, engine, sb)
        steps, batch_size, lr_hi, lr_lo = TRAIN_SCHEDULE[mid]
        t0 = time.perf_counter()

        last_loss = 0.0
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * frac))
            X_b, Y_b, loss_type = sb.generate_training_batch(batch_size)
            last_loss, _, _ = engine.train_step_supervised(
                X_b,
                Y_b,
                loss_type=loss_type,
                lr=lr,
                optimizer="Adam",
                weight_decay=1e-4,
                record=False,
            )

        after_metric = evaluate_model(mid, engine, sb)
        dt = time.perf_counter() - t0

        engine.model.extra_metadata["nn_studio_task"] = mid
        engine.model.extra_metadata["trained"] = "true"
        engine.model.extra_metadata["train_steps"] = str(steps)
        engine.model.extra_metadata["train_metric"] = after_metric
        engine.model.doc_string = f"[PRE-TRAINED // {after_metric}] {model.doc_string}"

        out_path = trained_dir / f"{base_path.stem}_trained.onnx"
        save_onnx_mlp(engine.model, out_path)
        sz_kb = out_path.stat().st_size / 1024.0
        print(
            f"[{mid}] {m['name']:22s} | {steps:4d} steps ({dt:4.2f}s) | loss={last_loss:.4f} | "
            f"BEFORE: {before_metric} -> AFTER: {after_metric} | {sz_kb:.1f} KB"
        )

    print(f"ALL {len(base_models)} MODELS PRE-TRAINED IN {time.perf_counter() - t_all:.2f}s -> {trained_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
