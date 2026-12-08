"""Pure-NumPy Neural Network inference, backpropagation, Adam/SGD, and ES-RL engine."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .onnx_codec import DenseLayer, OnnxMLPModel


@dataclass
class LayerStats:
    index: int
    name: str
    shape: str
    params: int
    activation: str
    w_min: float
    w_max: float
    w_mean: float
    w_std: float
    w_l2: float


def _activate(z: np.ndarray, act: str, leaky_alpha: float = 0.01) -> np.ndarray:
    if act == "Relu":
        return np.maximum(0.0, z)
    if act == "Tanh":
        return np.tanh(z)
    if act == "Sigmoid":
        zc = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-zc))
    if act == "LeakyRelu":
        return np.where(z > 0.0, z, leaky_alpha * z)
    if act == "Elu":
        return np.where(z > 0.0, z, np.exp(np.clip(z, -30.0, 0.0)) - 1.0).astype(np.float32)
    if act == "Selu":
        alpha_s = 1.6732632423543772
        scale_s = 1.0507009873554805
        return (scale_s * np.where(z > 0.0, z, alpha_s * (np.exp(np.clip(z, -30.0, 0.0)) - 1.0))).astype(np.float32)
    if act == "Gelu":
        # Tanh approximation
        c = 0.7978845608028654  # sqrt(2/pi)
        return (0.5 * z * (1.0 + np.tanh(c * (z + 0.044715 * z * z * z)))).astype(np.float32)
    return z


def _activate_grad(z: np.ndarray, a: np.ndarray, act: str, leaky_alpha: float = 0.01) -> np.ndarray:
    if act == "Relu":
        return (z > 0.0).astype(np.float32)
    if act == "Tanh":
        return (1.0 - a * a).astype(np.float32)
    if act == "Sigmoid":
        return (a * (1.0 - a)).astype(np.float32)
    if act == "LeakyRelu":
        return np.where(z > 0.0, 1.0, leaky_alpha).astype(np.float32)
    if act == "Elu":
        return np.where(z > 0.0, 1.0, a + 1.0).astype(np.float32)
    if act == "Selu":
        alpha_s = 1.6732632423543772
        scale_s = 1.0507009873554805
        return np.where(z > 0.0, scale_s, a + scale_s * alpha_s).astype(np.float32)
    if act == "Gelu":
        c = 0.7978845608028654
        u = c * (z + 0.044715 * z * z * z)
        th = np.tanh(u)
        sech2 = 1.0 - th * th
        du = c * (1.0 + 3.0 * 0.044715 * z * z)
        return (0.5 * (1.0 + th) + 0.5 * z * sech2 * du).astype(np.float32)
    return np.ones_like(z, dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(np.clip(shifted, -40.0, 40.0))
    return exps / np.sum(exps, axis=1, keepdims=True)


class NeuralEngine:
    """Stateful neural network runtime supporting live inference, supervised BP, and ES-RL."""

    def __init__(self, model: OnnxMLPModel):
        self.model = model.clone()
        self._baseline = model.clone()
        self._undo_stack: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        self.modified = False
        self.total_steps = 0
        self.last_activations: List[np.ndarray] = []
        self._opt_state: Dict[str, object] = {}
        self.reset_optimizer()

    @property
    def layers(self) -> List[DenseLayer]:
        return self.model.layers

    def reset_optimizer(self) -> None:
        self._opt_state = {
            "t": 0,
            "m_w": [np.zeros_like(l.weight) for l in self.layers],
            "v_w": [np.zeros_like(l.weight) for l in self.layers],
            "m_b": [np.zeros_like(l.bias) for l in self.layers],
            "v_b": [np.zeros_like(l.bias) for l in self.layers],
        }

    def push_snapshot(self, max_depth: int = 12) -> None:
        snap = [(l.weight.copy(), l.bias.copy()) for l in self.layers]
        self._undo_stack.append(snap)
        if len(self._undo_stack) > max_depth:
            self._undo_stack.pop(0)

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        snap = self._undo_stack.pop()
        for layer, (w, b) in zip(self.layers, snap):
            layer.weight = w
            layer.bias = b
        self.reset_optimizer()
        self.modified = True
        return True

    def reset_to_baseline(self) -> None:
        self.push_snapshot()
        self.model = self._baseline.clone()
        self.reset_optimizer()
        self.total_steps = 0
        self.modified = False

    def mark_saved(self) -> None:
        self._baseline = self.model.clone()
        self.modified = False

    def reinit_xavier(self, seed: Optional[int] = None) -> None:
        self.push_snapshot()
        rng = np.random.default_rng(seed)
        for l in self.layers:
            fan_in, fan_out = l.weight.shape
            if l.activation in ("Relu", "LeakyRelu"):
                std = np.sqrt(2.0 / max(1, fan_in))
            else:
                std = np.sqrt(2.0 / max(1, fan_in + fan_out))
            l.weight = rng.normal(0.0, std, size=l.weight.shape).astype(np.float32)
            l.bias = np.zeros_like(l.bias, dtype=np.float32)
        self.reset_optimizer()
        self.total_steps = 0
        self.modified = True

    def forward(self, x: np.ndarray, record: bool = True) -> np.ndarray:
        """Run forward pass on (in_dim,) or (batch, in_dim) float32 array."""
        arr = np.asarray(x, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)

        acts: List[np.ndarray] = [arr[0].copy()]
        curr = arr
        for layer in self.layers:
            z = curr @ layer.weight + layer.bias
            curr = _activate(z, layer.activation, layer.leaky_alpha)
            if record:
                acts.append(curr[0].copy())

        if record:
            self.last_activations = acts
        return curr[0] if single else curr

    def _forward_with_cache(self, x: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        curr = np.asarray(x, dtype=np.float32)
        for layer in self.layers:
            z = curr @ layer.weight + layer.bias
            a = _activate(z, layer.activation, layer.leaky_alpha)
            cache.append((curr, z, a))
            curr = a
        return curr, cache

    def train_step_supervised(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        loss_type: str = "mse",
        lr: float = 0.003,
        optimizer: str = "Adam",
        weight_decay: float = 1e-4,
        grad_clip: float = 2.0,
        record: bool = True,
    ) -> Tuple[float, float, float]:
        """Execute one supervised gradient update step. Returns (loss, metric, grad_norm)."""
        X_b = np.asarray(X, dtype=np.float32)
        if X_b.ndim == 1:
            X_b = X_b.reshape(1, -1)
        batch_n = max(1, X_b.shape[0])

        out, cache = self._forward_with_cache(X_b)
        if record:
            self.last_activations = [X_b[0].copy()] + [item[2][0].copy() for item in cache]

        if loss_type == "cross_entropy":
            probs = _softmax(out)
            if Y.ndim == 1 or (Y.ndim == 2 and Y.shape[1] == 1):
                cls_idx = np.asarray(Y, dtype=np.int64).reshape(-1)
                cls_idx = np.clip(cls_idx, 0, out.shape[1] - 1)
                loss = float(-np.mean(np.log(np.clip(probs[np.arange(batch_n), cls_idx], 1e-7, 1.0))))
                d_out = probs.copy()
                d_out[np.arange(batch_n), cls_idx] -= 1.0
                d_out /= batch_n
                metric = float(np.mean(np.argmax(probs, axis=1) == cls_idx))
            else:
                Y_b = np.asarray(Y, dtype=np.float32)
                loss = float(-np.mean(np.sum(Y_b * np.log(np.clip(probs, 1e-7, 1.0)), axis=1)))
                d_out = (probs - Y_b) / batch_n
                metric = float(np.mean(np.argmax(probs, axis=1) == np.argmax(Y_b, axis=1)))
        elif loss_type == "bce_logits":
            Y_b = np.asarray(Y, dtype=np.float32)
            sig = 1.0 / (1.0 + np.exp(-np.clip(out, -30.0, 30.0)))
            loss = float(
                -np.mean(
                    Y_b * np.log(np.clip(sig, 1e-7, 1.0))
                    + (1.0 - Y_b) * np.log(np.clip(1.0 - sig, 1e-7, 1.0))
                )
            )
            d_out = (sig - Y_b) / (batch_n * max(1, out.shape[1]))
            metric = float(np.mean((sig >= 0.5) == (Y_b >= 0.5)))
        elif loss_type == "huber":
            Y_b = np.asarray(Y, dtype=np.float32).reshape(out.shape)
            diff = out - Y_b
            abs_d = np.abs(diff)
            delta = 1.0
            quad = np.minimum(abs_d, delta)
            lin = abs_d - quad
            loss = float(np.mean(0.5 * quad * quad + delta * lin))
            d_out = np.where(abs_d <= delta, diff, delta * np.sign(diff)) / (batch_n * max(1, out.shape[1]))
            metric = float(np.mean(abs_d))
        else:  # mse
            Y_b = np.asarray(Y, dtype=np.float32).reshape(out.shape)
            diff = out - Y_b
            loss = float(np.mean(diff * diff))
            d_out = (2.0 * diff) / (batch_n * max(1, out.shape[1]))
            metric = float(np.sqrt(loss))

        # Backpropagation
        grads_w: List[np.ndarray] = [np.empty_like(l.weight) for l in self.layers]
        grads_b: List[np.ndarray] = [np.empty_like(l.bias) for l in self.layers]

        grad_a = d_out.astype(np.float32)
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            inp, z, a = cache[i]
            grad_z = grad_a * _activate_grad(z, a, layer.activation, layer.leaky_alpha)
            gw = inp.T @ grad_z
            if weight_decay > 0.0:
                gw = gw + weight_decay * layer.weight
            gb = np.sum(grad_z, axis=0)
            grads_w[i] = gw
            grads_b[i] = gb
            if i > 0:
                grad_a = grad_z @ layer.weight.T

        # Global gradient norm + clipping
        sq_norm = sum(float(np.sum(gw * gw) + np.sum(gb * gb)) for gw, gb in zip(grads_w, grads_b))
        grad_norm = float(np.sqrt(sq_norm))
        if grad_clip > 0.0 and grad_norm > grad_clip:
            scale = grad_clip / (grad_norm + 1e-8)
            grads_w = [gw * scale for gw in grads_w]
            grads_b = [gb * scale for gb in grads_b]

        self._apply_grads(grads_w, grads_b, lr=lr, optimizer=optimizer)
        self.total_steps += 1
        self.modified = True
        return loss, metric, grad_norm

    def _apply_grads(
        self,
        grads_w: List[np.ndarray],
        grads_b: List[np.ndarray],
        lr: float,
        optimizer: str,
    ) -> None:
        state = self._opt_state
        t = int(state["t"]) + 1  # type: ignore[arg-type]
        state["t"] = t
        m_w: List[np.ndarray] = state["m_w"]  # type: ignore[assignment]
        v_w: List[np.ndarray] = state["v_w"]  # type: ignore[assignment]
        m_b: List[np.ndarray] = state["m_b"]  # type: ignore[assignment]
        v_b: List[np.ndarray] = state["v_b"]  # type: ignore[assignment]

        if optimizer.upper().startswith("SGD"):
            beta = 0.9
            for i, layer in enumerate(self.layers):
                m_w[i] = beta * m_w[i] + grads_w[i]
                m_b[i] = beta * m_b[i] + grads_b[i]
                layer.weight = (layer.weight - lr * m_w[i]).astype(np.float32)
                layer.bias = (layer.bias - lr * m_b[i]).astype(np.float32)
        else:  # Adam
            b1, b2, eps = 0.9, 0.999, 1e-8
            b1_corr = 1.0 - (b1 ** t)
            b2_corr = 1.0 - (b2 ** t)
            for i, layer in enumerate(self.layers):
                m_w[i] = b1 * m_w[i] + (1.0 - b1) * grads_w[i]
                v_w[i] = b2 * v_w[i] + (1.0 - b2) * (grads_w[i] * grads_w[i])
                mw_hat = m_w[i] / b1_corr
                vw_hat = v_w[i] / b2_corr
                layer.weight = (layer.weight - lr * mw_hat / (np.sqrt(vw_hat) + eps)).astype(np.float32)

                m_b[i] = b1 * m_b[i] + (1.0 - b1) * grads_b[i]
                v_b[i] = b2 * v_b[i] + (1.0 - b2) * (grads_b[i] * grads_b[i])
                mb_hat = m_b[i] / b1_corr
                vb_hat = v_b[i] / b2_corr
                layer.bias = (layer.bias - lr * mb_hat / (np.sqrt(vb_hat) + eps)).astype(np.float32)

    def train_step_es(
        self,
        eval_fn: Callable[["NeuralEngine"], float],
        sigma: float = 0.04,
        lr: float = 0.015,
        pop_size: int = 12,
        seed: Optional[int] = None,
    ) -> Tuple[float, float, float]:
        """Antithetic Evolution Strategies step for RL/Control environments.

        Returns (-mean_reward, best_reward, update_norm) so the training chart plots
        loss-like downward trend and upward reward metric simultaneously.
        """
        rng = np.random.default_rng(seed)
        half = max(2, pop_size // 2)

        orig_w = [l.weight.copy() for l in self.layers]
        orig_b = [l.bias.copy() for l in self.layers]

        noise_w = [[rng.normal(0.0, 1.0, size=l.weight.shape).astype(np.float32) for l in self.layers] for _ in range(half)]
        noise_b = [[rng.normal(0.0, 1.0, size=l.bias.shape).astype(np.float32) for l in self.layers] for _ in range(half)]

        rewards_pos = np.zeros(half, dtype=np.float32)
        rewards_neg = np.zeros(half, dtype=np.float32)

        for k in range(half):
            for i, l in enumerate(self.layers):
                l.weight = orig_w[i] + sigma * noise_w[k][i]
                l.bias = orig_b[i] + sigma * noise_b[k][i]
            rewards_pos[k] = float(eval_fn(self))

            for i, l in enumerate(self.layers):
                l.weight = orig_w[i] - sigma * noise_w[k][i]
                l.bias = orig_b[i] - sigma * noise_b[k][i]
            rewards_neg[k] = float(eval_fn(self))

        # Restore before applying step
        for i, l in enumerate(self.layers):
            l.weight = orig_w[i]
            l.bias = orig_b[i]

        all_r = np.concatenate([rewards_pos, rewards_neg])
        std_r = float(np.std(all_r))
        if std_r < 1e-6:
            std_r = 1.0
        adv = (rewards_pos - rewards_neg) / (2.0 * std_r)

        grads_w: List[np.ndarray] = [np.zeros_like(l.weight) for l in self.layers]
        grads_b: List[np.ndarray] = [np.zeros_like(l.bias) for l in self.layers]
        for k in range(half):
            for i in range(len(self.layers)):
                grads_w[i] -= (adv[k] / (half * sigma)) * noise_w[k][i]
                grads_b[i] -= (adv[k] / (half * sigma)) * noise_b[k][i]

        sq_norm = sum(float(np.sum(gw * gw) + np.sum(gb * gb)) for gw, gb in zip(grads_w, grads_b))
        self._apply_grads(grads_w, grads_b, lr=lr, optimizer="Adam")
        self.total_steps += 1
        self.modified = True

        mean_r = float(np.mean(all_r))
        best_r = float(np.max(all_r))
        return -mean_r, best_r, float(np.sqrt(sq_norm))

    def layer_stats(self) -> List[LayerStats]:
        stats: List[LayerStats] = []
        for idx, l in enumerate(self.layers):
            w = l.weight
            stats.append(
                LayerStats(
                    index=idx,
                    name=f"L{idx} ({l.w_name}/{l.b_name})",
                    shape=f"{l.in_dim}x{l.out_dim} + {l.out_dim}",
                    params=l.param_count,
                    activation=l.activation,
                    w_min=float(np.min(w)),
                    w_max=float(np.max(w)),
                    w_mean=float(np.mean(w)),
                    w_std=float(np.std(w)),
                    w_l2=float(np.linalg.norm(w)),
                )
            )
        return stats

    def flat_weights(self) -> np.ndarray:
        return np.concatenate([l.weight.reshape(-1) for l in self.layers])


def load_dataset_file(path: str | Path, in_dim: int, out_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Load a CSV or JSON supervised dataset matching (in_dim, out_dim)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "x" in obj and "y" in obj:
            X = np.asarray(obj["x"], dtype=np.float32)
            Y = np.asarray(obj["y"], dtype=np.float32)
        elif isinstance(obj, list):
            X = np.asarray([row["x"] for row in obj], dtype=np.float32)
            Y = np.asarray([row["y"] for row in obj], dtype=np.float32)
        else:
            raise ValueError("JSON dataset must have {'x': [...], 'y': [...]} or [{'x':..., 'y':...}]")
    else:
        rows: List[List[float]] = []
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                try:
                    vals = [float(c.strip()) for c in row]
                except ValueError:
                    continue  # Skip header row
                if len(vals) >= in_dim + 1:
                    rows.append(vals)
        if not rows:
            raise ValueError("No numeric rows found in CSV file.")
        arr = np.asarray(rows, dtype=np.float32)
        X = arr[:, :in_dim]
        Y = arr[:, in_dim:]
        if Y.shape[1] > out_dim:
            Y = Y[:, :out_dim]

    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != in_dim:
        raise ValueError(f"Expected {in_dim} input columns, got {X.shape[1]}")
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.shape[1] not in (1, out_dim):
        raise ValueError(f"Expected 1 class index or {out_dim} target columns, got {Y.shape[1]}")
    return X, Y
