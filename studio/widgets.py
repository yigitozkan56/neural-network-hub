"""Custom Monochrome Brutalist PyQt6 telemetry & topology widgets."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from .onnx_codec import OnnxMLPModel


def _mono(size: int = 8, bold: bool = False) -> QFont:
    f = QFont("JetBrains Mono", size)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setBold(bold)
    return f


class NeuralGraphWidget(QWidget):
    """Live topology visualizer reflecting current activations from forward passes."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(145)
        self._layer_sizes: List[int] = [4, 6, 6, 1]
        self._layer_labels: List[str] = ["IN", "H1", "H2", "OUT"]
        self._activations: List[np.ndarray] = []

    def set_model(self, model: OnnxMLPModel, activations: Optional[List[np.ndarray]] = None) -> None:
        sizes = [model.in_dim] + [l.out_dim for l in model.layers]
        labels = ["IN"] + [f"H{i+1}" for i in range(len(model.layers) - 1)] + ["OUT"]
        self._layer_sizes = sizes
        self._layer_labels = labels
        self._activations = activations or []
        self.update()

    def set_activations(self, activations: List[np.ndarray]) -> None:
        self._activations = activations
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#000000"))

        p.setPen(QPen(QColor("#2A2A2A"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        n_layers = len(self._layer_sizes)
        if n_layers < 2:
            return

        pad_x = 34
        top_y, bot_y = 22, h - 22
        usable_w = max(1, w - pad_x * 2)
        usable_h = max(1, bot_y - top_y)

        coords: List[List[Tuple[float, float, float]]] = []
        for li, raw_cnt in enumerate(self._layer_sizes):
            x = pad_x + (li / (n_layers - 1)) * usable_w
            vis_cnt = max(1, min(8, raw_cnt))
            act_vec = self._activations[li] if li < len(self._activations) else None
            layer_pts: List[Tuple[float, float, float]] = []
            for ni in range(vis_cnt):
                y = top_y + usable_h * 0.5 if vis_cnt == 1 else top_y + ((ni + 0.5) / vis_cnt) * usable_h
                val = 0.25
                if act_vec is not None and len(act_vec) > 0:
                    idx = min(len(act_vec) - 1, int(ni * len(act_vec) / vis_cnt))
                    val = float(np.clip(abs(act_vec[idx]), 0.0, 1.5) / 1.5)
                layer_pts.append((x, y, val))
            coords.append(layer_pts)

        # Synapses
        for li in range(n_layers - 1):
            curr = coords[li]
            nxt = coords[li + 1]
            for ax, ay, aval in curr:
                for bx, by, bval in nxt:
                    intensity = int(34 + min(1.0, 0.5 * (aval + bval)) * 145)
                    p.setPen(QPen(QColor(intensity, intensity, intensity), 1))
                    p.drawLine(int(ax), int(ay), int(bx), int(by))

        # Nodes & Labels
        p.setFont(_mono(7, bold=True))
        for li, layer_pts in enumerate(coords):
            for x, y, val in layer_pts:
                fill_v = int(val * 245)
                p.setPen(QPen(QColor("#FFFFFF") if val > 0.35 else QColor("#888888"), 1.2))
                p.setBrush(QColor(fill_v, fill_v, fill_v))
                p.drawEllipse(int(x - 4), int(y - 4), 8, 8)
            lx = layer_pts[0][0]
            p.setPen(QColor("#888888"))
            lbl = f"{self._layer_labels[li]}({self._layer_sizes[li]})"
            p.drawText(int(lx - 26), h - 6, 52, 14, Qt.AlignmentFlag.AlignCenter, lbl)

        p.setPen(QColor("#888888"))
        p.drawText(8, 13, "LIVE_TOPOLOGY_ACTIVATIONS")


class OutputBarsWidget(QWidget):
    """Compact horizontal bar telemetry for model outputs."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(130)
        self._labels: List[str] = ["OUT_00"]
        self._values = np.zeros(1, dtype=np.float32)

    def set_data(self, labels: List[str], values: np.ndarray) -> None:
        self._labels = labels
        self._values = np.asarray(values, dtype=np.float32).reshape(-1)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#000000"))
        p.setPen(QPen(QColor("#2A2A2A"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        vals = self._values
        n = len(vals)
        if n == 0:
            return

        # For large classification heads (12 or 36), show top 6 sorted classes!
        if n > 8:
            exps = np.exp(np.clip(vals - np.max(vals), -30.0, 30.0))
            probs = exps / np.sum(exps)
            order = np.argsort(-probs)[:6]
            items = [
                (self._labels[i] if i < len(self._labels) else f"CLS_{i:02d}", float(probs[i]), f"{probs[i]*100:5.1f}%")
                for i in order
            ]
            max_abs = 1.0
        else:
            max_abs = max(1.0, float(np.max(np.abs(vals))))
            items = [
                (self._labels[i] if i < len(self._labels) else f"OUT_{i:02d}", float(vals[i]), f"{vals[i]:+6.3f}")
                for i in range(n)
            ]

        p.setFont(_mono(8, bold=True))
        p.setPen(QColor("#888888"))
        p.drawText(8, 15, f"OUTPUT_HEAD [{n}D]")

        top_pad = 22
        row_h = max(16, (h - top_pad - 6) // max(1, len(items)))
        bar_x = 98
        bar_w = max(40, w - bar_x - 66)

        for idx, (lbl, val, txt) in enumerate(items):
            y = top_pad + idx * row_h
            p.setPen(QColor("#FFFFFF") if idx == 0 and n > 8 else QColor("#CCCCCC"))
            p.drawText(8, y, 86, row_h, Qt.AlignmentFlag.AlignVCenter, lbl[:11])

            p.setPen(QPen(QColor("#2A2A2A"), 1))
            p.setBrush(QColor("#0A0A0A"))
            p.drawRect(bar_x, y + 3, bar_w, max(6, row_h - 6))

            frac = float(np.clip(abs(val) / max_abs, 0.0, 1.0))
            fill_w = int(bar_w * frac)
            if fill_w > 0:
                col = QColor("#FFFFFF") if val >= 0 else QColor("#888888")
                p.fillRect(bar_x + 1, y + 4, max(1, fill_w - 2), max(4, row_h - 8), col)

            p.setPen(QColor("#EAEAEA"))
            p.drawText(bar_x + bar_w + 6, y, 56, row_h, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, txt)


class SparklineWidget(QWidget):
    """Monochrome live loss & metric/reward plot."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.losses: List[float] = []
        self.metrics: List[float] = []
        self.metric_name: str = "METRIC"

    def clear(self, metric_name: str = "METRIC") -> None:
        self.losses.clear()
        self.metrics.clear()
        self.metric_name = metric_name
        self.update()

    def append_point(self, loss: float, metric: float) -> None:
        self.losses.append(float(loss))
        self.metrics.append(float(metric))
        if len(self.losses) > 240:
            self.losses = self.losses[-240:]
            self.metrics = self.metrics[-240:]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#000000"))
        p.setPen(QPen(QColor("#2A2A2A"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        ox, oy, gw, gh = 12, 26, max(10, w - 24), max(10, h - 42)
        p.setPen(QPen(QColor("#161616"), 1))
        for k in range(1, 4):
            gy = int(oy + (k / 4.0) * gh)
            p.drawLine(ox, gy, ox + gw, gy)

        p.setFont(_mono(8, bold=True))
        if not self.losses:
            p.setPen(QColor("#666666"))
            p.drawText(0, 0, w, h, Qt.AlignmentFlag.AlignCenter, "NO TRAINING STEPS YET // PRESS [ START TRAINING ]")
            return

        def _plot(series: List[float], color: QColor, style: Qt.PenStyle) -> None:
            if len(series) < 2:
                return
            mn, mx = min(series), max(series)
            span = max(1e-6, mx - mn)
            p.setPen(QPen(color, 1.6, style))
            pts = [
                (
                    int(ox + (i / max(1, len(series) - 1)) * gw),
                    int(oy + gh - ((v - mn) / span) * gh),
                )
                for i, v in enumerate(series)
            ]
            for i in range(len(pts) - 1):
                p.drawLine(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])

        _plot(self.losses, QColor("#FFFFFF"), Qt.PenStyle.SolidLine)
        _plot(self.metrics, QColor("#888888"), Qt.PenStyle.DashLine)

        p.setPen(QColor("#FFFFFF"))
        p.drawText(
            12,
            16,
            f"LOSS (SOLID): {self.losses[-1]:.5f}  |  {self.metric_name} (DASHED): {self.metrics[-1]:.4f}",
        )


class WeightHistWidget(QWidget):
    """Monochrome weight distribution histogram."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._bins = np.zeros(24, dtype=np.int32)
        self._edges = np.linspace(-1.0, 1.0, 25)

    def set_weights(self, flat: np.ndarray) -> None:
        if flat.size == 0:
            self._bins.fill(0)
        else:
            counts, edges = np.histogram(flat, bins=24)
            self._bins = counts.astype(np.int32)
            self._edges = edges
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#000000"))
        p.setPen(QPen(QColor("#2A2A2A"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        p.setFont(_mono(8, bold=True))
        p.setPen(QColor("#888888"))
        p.drawText(8, 14, f"WEIGHT_DISTRIBUTION [{self._edges[0]:+.3f} .. {self._edges[-1]:+.3f}]")

        mx = max(1, int(np.max(self._bins)))
        ox, oy, gw, gh = 10, 20, w - 20, h - 28
        bw = gw / len(self._bins)
        for i, cnt in enumerate(self._bins):
            bh = int((cnt / mx) * gh)
            if bh > 0:
                p.fillRect(int(ox + i * bw + 1), int(oy + gh - bh), max(2, int(bw - 2)), bh, QColor("#EAEAEA"))
