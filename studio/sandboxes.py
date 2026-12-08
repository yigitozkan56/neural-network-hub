"""Interactive Monochrome Brutalist sandboxes & task environments for all 10 models."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .nn_engine import NeuralEngine

# Shared monochrome palette
C_BG = QColor("#000000")
C_SURFACE = QColor("#0A0A0A")
C_GRID = QColor("#1A1A1A")
C_BORDER = QColor("#2A2A2A")
C_MID = QColor("#666666")
C_MUTED = QColor("#888888")
C_LIGHT = QColor("#CCCCCC")
C_FG = QColor("#FFFFFF")


def _mono_font(size: int = 9, bold: bool = False) -> QFont:
    f = QFont("JetBrains Mono", size)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setBold(bold)
    return f


class BaseSandbox(QWidget):
    """Abstract base for all domain sandboxes."""

    inputChanged = pyqtSignal(object)
    sampleCaptured = pyqtSignal(int)

    supports_sim: bool = False
    supports_rl: bool = False
    default_loss: str = "mse"

    def __init__(self, in_dim: int, out_dim: int, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.last_output = np.zeros(out_dim, dtype=np.float32)
        self._samples_x: List[np.ndarray] = []
        self._samples_y: List[np.ndarray] = []
        self._rng = np.random.default_rng(42)

    def get_input(self) -> np.ndarray:
        return np.zeros(self.in_dim, dtype=np.float32)

    def set_output(self, y: np.ndarray) -> None:
        self.last_output = np.asarray(y, dtype=np.float32).reshape(-1)
        self.update()

    def step_sim(self, engine: NeuralEngine) -> None:
        pass

    def reset_sim(self) -> None:
        pass

    def output_labels(self) -> List[str]:
        return [f"OUT_{i:02d}" for i in range(self.out_dim)]

    def generate_training_batch(self, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, str]:
        raise NotImplementedError

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        return 0.0

    def add_user_sample(self, x: np.ndarray, y: np.ndarray) -> int:
        self._samples_x.append(np.asarray(x, dtype=np.float32).copy())
        self._samples_y.append(np.asarray(y, dtype=np.float32).copy())
        count = len(self._samples_x)
        self.sampleCaptured.emit(count)
        return count

    def get_user_dataset(self) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
        if not self._samples_x:
            return None
        return (
            np.stack(self._samples_x, axis=0),
            np.stack(self._samples_y, axis=0),
            self.default_loss,
        )

    def clear_user_dataset(self) -> None:
        self._samples_x.clear()
        self._samples_y.clear()
        self.sampleCaptured.emit(0)

    def user_sample_count(self) -> int:
        return len(self._samples_x)


# ===========================================================================
# 01 // INVERTED PENDULUM RL
# ===========================================================================


class _PendulumCanvas(QWidget):
    def __init__(self, owner: "PendulumSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        # Grid
        p.setPen(QPen(C_GRID, 1))
        for gx in range(0, w, 32):
            p.drawLine(gx, 0, gx, h)
        for gy in range(0, h, 32):
            p.drawLine(0, gy, w, gy)

        rail_y = int(h * 0.72)
        p.setPen(QPen(C_BORDER, 2))
        p.drawLine(24, rail_y, w - 24, rail_y)

        # Center target tick
        cx = w * 0.5
        p.setPen(QPen(C_MID, 1, Qt.PenStyle.DashLine))
        p.drawLine(int(cx), 24, int(cx), rail_y + 14)

        cart_x = cx + (self.owner.x / 2.4) * (w * 0.36)
        cart_w, cart_h = 56, 24

        # Force arrow
        force = float(np.clip(self.owner.last_force, -1.5, 1.5))
        if abs(force) > 0.04:
            p.setPen(QPen(C_FG, 2))
            arrow_len = force * 36.0
            p.drawLine(int(cart_x), rail_y - 12, int(cart_x + arrow_len), rail_y - 12)

        # Cart
        p.setPen(QPen(C_FG, 1.5))
        p.setBrush(C_SURFACE)
        p.drawRect(int(cart_x - cart_w / 2), rail_y - cart_h, cart_w, cart_h)

        # Pole
        pole_len = min(h * 0.48, 128.0)
        theta = self.owner.theta
        tip_x = cart_x + math.sin(theta) * pole_len
        tip_y = (rail_y - cart_h) - math.cos(theta) * pole_len
        p.setPen(QPen(C_FG, 4))
        p.drawLine(int(cart_x), rail_y - cart_h, int(tip_x), int(tip_y))
        p.setBrush(C_FG)
        p.drawEllipse(int(tip_x - 5), int(tip_y - 5), 10, 10)

        # HUD
        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(
            12,
            20,
            f"X: {self.owner.x:+.2f}m  THETA: {math.degrees(self.owner.theta):+.1f}deg  "
            f"TORQUE: {self.owner.last_force:+.3f}  ALIVE: {self.owner.alive_steps}",
        )


class PendulumSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "mse"

    def __init__(self, in_dim: int = 4, out_dim: int = 1, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.x = 0.0
        self.x_dot = 0.0
        self.theta = 0.08
        self.theta_dot = 0.0
        self.last_force = 0.0
        self.alive_steps = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.canvas = _PendulumCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        btn_l = QPushButton("[ <- IMPULSE LEFT ]")
        btn_r = QPushButton("[ IMPULSE RIGHT -> ]")
        btn_rst = QPushButton("[ RESET POLE ]")
        btn_l.clicked.connect(lambda: self._impulse(-0.65))
        btn_r.clicked.connect(lambda: self._impulse(+0.65))
        btn_rst.clicked.connect(self.reset_sim)
        for b in (btn_l, btn_r, btn_rst):
            bar.addWidget(b)
        layout.addLayout(bar)

    def output_labels(self) -> List[str]:
        return ["WHEEL_TORQUE"]

    def get_input(self) -> np.ndarray:
        return np.array([self.x, self.x_dot, self.theta, self.theta_dot], dtype=np.float32)

    def _impulse(self, dv: float) -> None:
        self.theta_dot += dv
        self.x_dot -= dv * 0.2
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def reset_sim(self) -> None:
        self.x = 0.0
        self.x_dot = 0.0
        self.theta = float(self._rng.uniform(-0.12, 0.12))
        self.theta_dot = 0.0
        self.last_force = 0.0
        self.alive_steps = 0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _physics_step(self, x: float, x_dot: float, theta: float, theta_dot: float, action: float) -> Tuple[float, float, float, float, bool]:
        force = float(np.clip(action, -1.0, 1.0)) * 10.0
        g, mc, mp, length = 9.81, 1.0, 0.1, 0.5
        total_m = mc + mp
        cost = math.cos(theta)
        sint = math.sin(theta)
        temp = (force + mp * length * theta_dot * theta_dot * sint) / total_m
        theta_acc = (g * sint - cost * temp) / (length * (4.0 / 3.0 - mp * cost * cost / total_m))
        x_acc = temp - mp * length * theta_acc * cost / total_m
        dt = 0.02
        nx = x + dt * x_dot
        nx_dot = x_dot + dt * x_acc
        ntheta = theta + dt * theta_dot
        ntheta_dot = theta_dot + dt * theta_acc
        done = abs(nx) > 2.4 or abs(ntheta) > 0.45
        return nx, nx_dot, ntheta, ntheta_dot, done

    def step_sim(self, engine: NeuralEngine) -> None:
        state = self.get_input()
        out = engine.forward(state)
        self.set_output(out)
        act = float(np.tanh(out[0]))
        self.last_force = act
        nx, nxd, nt, ntd, done = self._physics_step(self.x, self.x_dot, self.theta, self.theta_dot, act)
        if done:
            self.reset_sim()
            return
        self.x, self.x_dot, self.theta, self.theta_dot = nx, nxd, nt, ntd
        self.alive_steps += 1
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        X = np.column_stack(
            [
                self._rng.uniform(-1.5, 1.5, batch_size),
                self._rng.uniform(-1.8, 1.8, batch_size),
                self._rng.uniform(-0.35, 0.35, batch_size),
                self._rng.uniform(-2.0, 2.0, batch_size),
            ]
        ).astype(np.float32)
        # Stabilizing LQR/PD policy target
        u = np.clip(2.6 * X[:, 2] + 0.85 * X[:, 3] + 0.18 * X[:, 0] + 0.32 * X[:, 1], -1.0, 1.0)
        return X, u.reshape(-1, 1).astype(np.float32), "mse"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        total_r = 0.0
        for init_theta in (-0.12, 0.12):
            x, xd, th, thd = 0.0, 0.0, init_theta, 0.0
            for _ in range(120):
                out = engine.forward(np.array([x, xd, th, thd], dtype=np.float32), record=False)
                act = float(np.tanh(out[0]))
                x, xd, th, thd, done = self._physics_step(x, xd, th, thd, act)
                total_r += 1.0 - 0.5 * abs(th) - 0.1 * abs(x)
                if done:
                    break
        return total_r / 2.0


# ===========================================================================
# 02 // BIPEDAL WALKER 3D
# ===========================================================================


class _BipedalCanvas(QWidget):
    def __init__(self, owner: "BipedalSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        ground_y = int(h * 0.78)
        slope_rad = math.radians(self.owner.slope_deg)
        p.setPen(QPen(C_BORDER, 2))
        dy = math.tan(slope_rad) * (w * 0.5)
        p.drawLine(0, int(ground_y + dy), w, int(ground_y - dy))

        # Scrolling terrain markers
        p.setPen(QPen(C_GRID, 1))
        offset = int((self.owner.distance * 40.0) % 40)
        for gx in range(-offset, w, 40):
            p.drawLine(gx, ground_y - 4, gx, ground_y + 12)

        hip_x = w * 0.45
        hip_y = ground_y - 78 + math.sin(self.owner.phase * 2.0) * 4.0

        # Torso
        p.setPen(QPen(C_FG, 3))
        p.drawLine(int(hip_x), int(hip_y), int(hip_x + self.owner.pitch * 30), int(hip_y - 42))
        p.setBrush(C_SURFACE)
        p.drawRect(int(hip_x + self.owner.pitch * 30 - 9), int(hip_y - 54), 18, 12)

        # Two legs driven by network outputs (6 torques)
        torques = self.owner.last_output
        for idx, (col, base_shift) in enumerate(((C_FG, 0.0), (C_MUTED, math.pi))):
            h_ang = float(np.clip(torques[idx * 3] if len(torques) > idx * 3 else 0.0, -0.8, 0.8))
            k_ang = float(np.clip(torques[idx * 3 + 1] if len(torques) > idx * 3 + 1 else 0.3, -0.9, 0.9))
            a_ang = float(np.clip(torques[idx * 3 + 2] if len(torques) > idx * 3 + 2 else 0.0, -0.5, 0.5))

            theta_h = 0.45 * math.sin(self.owner.phase + base_shift) + h_ang * 0.45
            theta_k = max(0.05, 0.55 * math.cos(self.owner.phase + base_shift) + 0.55 + k_ang * 0.35)

            kx = hip_x + math.sin(theta_h) * 38
            ky = hip_y + math.cos(theta_h) * 38
            ax = kx + math.sin(theta_h - theta_k) * 38
            ay = ky + math.cos(theta_h - theta_k) * 38
            fx = ax + math.cos(a_ang) * 14
            fy = ay + math.sin(a_ang) * 6

            p.setPen(QPen(col, 3 if idx == 0 else 2))
            p.drawLine(int(hip_x), int(hip_y), int(kx), int(ky))
            p.drawLine(int(kx), int(ky), int(ax), int(ay))
            p.drawLine(int(ax), int(ay), int(fx), int(fy))

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(12, 20, f"DIST: {self.owner.distance:+.2f}m  SLOPE: {self.owner.slope_deg:+.1f}deg  PHASE: {self.owner.phase:.2f}rad")


class BipedalSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "mse"

    def __init__(self, in_dim: int = 14, out_dim: int = 6, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.phase = 0.0
        self.distance = 0.0
        self.pitch = 0.05
        self.slope_deg = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.canvas = _BipedalCanvas(self)
        layout.addWidget(self.canvas, 1)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        lbl = QLabel("TERRAIN_SLOPE")
        self.slope_slider = QSlider(Qt.Orientation.Horizontal)
        self.slope_slider.setRange(-15, 15)
        self.slope_slider.setValue(0)
        self.slope_slider.valueChanged.connect(self._on_slope)
        btn_rst = QPushButton("[ RESET GAIT ]")
        btn_rst.clicked.connect(self.reset_sim)
        ctrl.addWidget(lbl)
        ctrl.addWidget(self.slope_slider, 1)
        ctrl.addWidget(btn_rst)
        layout.addLayout(ctrl)

    def output_labels(self) -> List[str]:
        return ["L_HIP", "L_KNEE", "L_ANKLE", "R_HIP", "R_KNEE", "R_ANKLE"]

    def _on_slope(self, v: int) -> None:
        self.slope_deg = float(v)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def get_input(self) -> np.ndarray:
        p = self.phase
        s = math.sin(p)
        c = math.cos(p)
        slope_r = math.radians(self.slope_deg)
        vec = np.array(
            [
                s, c, -s, -c,
                math.sin(2 * p) * 0.5, math.cos(2 * p) * 0.5,
                self.pitch, -self.pitch * 0.4,
                math.sin(slope_r), math.cos(slope_r),
                float(np.clip(self.last_output[0] if len(self.last_output) > 0 else 0.0, -1, 1)),
                float(np.clip(self.last_output[3] if len(self.last_output) > 3 else 0.0, -1, 1)),
                0.85,
                0.0,
            ],
            dtype=np.float32,
        )
        return vec[: self.in_dim]

    def reset_sim(self) -> None:
        self.phase = 0.0
        self.distance = 0.0
        self.pitch = 0.05
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def step_sim(self, engine: NeuralEngine) -> None:
        x = self.get_input()
        out = np.tanh(engine.forward(x))
        self.set_output(out)
        stride_drive = float(abs(out[0] - out[3]) + 0.4 * (abs(out[1]) + abs(out[4])))
        self.phase = (self.phase + 0.14) % (2.0 * math.pi)
        self.distance += 0.04 * (0.4 + 0.6 * min(1.5, stride_drive))
        self.pitch = float(np.clip(0.15 * self.slope_deg / 15.0 + 0.08 * math.sin(self.phase), -0.4, 0.4))
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        phases = self._rng.uniform(0.0, 2.0 * math.pi, batch_size)
        slopes = self._rng.uniform(-0.26, 0.26, batch_size)
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            ph, sl = phases[i], slopes[i]
            X[i, :10] = [
                math.sin(ph), math.cos(ph), -math.sin(ph), -math.cos(ph),
                0.5 * math.sin(2 * ph), 0.5 * math.cos(2 * ph),
                0.15 * sl, -0.05, math.sin(sl), math.cos(sl),
            ]
            X[i, 12] = 0.85
            Y[i] = [
                0.7 * math.sin(ph) + 0.2 * sl,
                0.6 * max(0.0, math.cos(ph)),
                -0.35 * math.sin(ph),
                0.7 * math.sin(ph + math.pi) + 0.2 * sl,
                0.6 * max(0.0, math.cos(ph + math.pi)),
                -0.35 * math.sin(ph + math.pi),
            ]
        return X, Y, "mse"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        phase, dist = 0.0, 0.0
        for _ in range(40):
            x = np.zeros(self.in_dim, dtype=np.float32)
            x[0], x[1], x[2], x[3] = math.sin(phase), math.cos(phase), -math.sin(phase), -math.cos(phase)
            x[12] = 0.85
            out = np.tanh(engine.forward(x, record=False))
            sym = abs(out[0] - out[3])
            phase = (phase + 0.25) % (2.0 * math.pi)
            dist += 0.1 * sym - 0.05 * abs(out[0] + out[3])
        return float(dist)


# ===========================================================================
# 03 // FOV MAZE EXPLORER
# ===========================================================================


class _MazeCanvas(QWidget):
    def __init__(self, owner: "MazeSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        sz = min(self.width(), self.height()) - 20
        ox = (self.width() - sz) * 0.5
        oy = (self.height() - sz) * 0.5
        cell = sz / self.owner.grid_n
        c = int((event.position().x() - ox) // cell)
        r = int((event.position().y() - oy) // cell)
        if 0 < r < self.owner.grid_n - 1 and 0 < c < self.owner.grid_n - 1:
            if (r, c) != (self.owner.goal_r, self.owner.goal_c):
                self.owner.grid[r, c] = 0 if self.owner.grid[r, c] else 1
                self.owner.inputChanged.emit(self.owner.get_input())
                self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        n = self.owner.grid_n
        sz = min(w, h) - 24
        ox = (w - sz) * 0.5
        oy = (h - sz) * 0.5
        cell = sz / n

        for r in range(n):
            for c in range(n):
                rx, ry = int(ox + c * cell), int(oy + r * cell)
                if self.owner.grid[r, c] == 1:
                    p.fillRect(rx, ry, int(cell) + 1, int(cell) + 1, C_FG)
                else:
                    p.setPen(QPen(C_GRID, 1))
                    p.drawRect(rx, ry, int(cell), int(cell))

        # Goal marker
        gx = ox + (self.owner.goal_c + 0.5) * cell
        gy = oy + (self.owner.goal_r + 0.5) * cell
        p.setPen(QPen(C_FG, 2))
        p.setBrush(C_BG)
        p.drawRect(int(gx - cell * 0.25), int(gy - cell * 0.25), int(cell * 0.5), int(cell * 0.5))

        # FOV rays
        bx = ox + self.owner.bot_x * cell
        by = oy + self.owner.bot_y * cell
        rays = self.owner.cast_rays()
        p.setPen(QPen(C_MUTED, 1, Qt.PenStyle.DashLine))
        for ang_off, dist in rays:
            ang = self.owner.bot_ang + ang_off
            ex = ox + (self.owner.bot_x + math.cos(ang) * dist) * cell
            ey = oy + (self.owner.bot_y + math.sin(ang) * dist) * cell
            p.drawLine(int(bx), int(by), int(ex), int(ey))

        # Bot triangle
        p.setPen(QPen(C_FG, 2))
        p.setBrush(C_FG)
        a = self.owner.bot_ang
        r_px = cell * 0.32
        poly = QPolygonF()
        for off, mult in ((0.0, 1.0), (2.4, 0.75), (-2.4, 0.75)):
            px = bx + math.cos(a + off) * r_px * mult
            py = by + math.sin(a + off) * r_px * mult
            poly.append(QPointF_safe(px, py))
        p.drawPolygon(poly)

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(10, 18, "CLICK CELLS TO EDIT WALLS  |  GOAL: [SQUARE]")


def QPointF_safe(x: float, y: float):
    from PyQt6.QtCore import QPointF
    return QPointF(x, y)


class MazeSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "cross_entropy"

    def __init__(self, in_dim: int = 7, out_dim: int = 3, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.grid_n = 9
        self.grid = np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, 0, 0, 1],
                [1, 0, 1, 0, 1, 0, 1, 0, 1],
                [1, 0, 1, 0, 0, 0, 1, 0, 1],
                [1, 0, 1, 1, 1, 0, 1, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 0, 1],
                [1, 1, 1, 0, 1, 1, 1, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 0, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.int32,
        )
        self.goal_r, self.goal_c = 7, 7
        self.bot_x, self.bot_y, self.bot_ang = 1.5, 1.5, 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.canvas = _MazeCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        btn_rst = QPushButton("[ RESET BOT ]")
        btn_clr = QPushButton("[ CLEAR INNER WALLS ]")
        btn_rst.clicked.connect(self.reset_sim)
        btn_clr.clicked.connect(self._clear_walls)
        bar.addWidget(btn_rst)
        bar.addWidget(btn_clr)
        layout.addLayout(bar)

    def output_labels(self) -> List[str]:
        return ["TURN_LEFT", "MOVE_FWD", "TURN_RIGHT"]

    def _clear_walls(self) -> None:
        self.grid[1:-1, 1:-1] = 0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def cast_rays(self, bx: Optional[float] = None, by: Optional[float] = None, bang: Optional[float] = None) -> List[Tuple[float, float]]:
        x0 = self.bot_x if bx is None else bx
        y0 = self.bot_y if by is None else by
        a0 = self.bot_ang if bang is None else bang
        offsets = [-0.9, -0.45, 0.0, 0.45, 0.9]
        res: List[Tuple[float, float]] = []
        for off in offsets:
            ang = a0 + off
            dx, dy = math.cos(ang) * 0.08, math.sin(ang) * 0.08
            dist = 0.0
            px, py = x0, y0
            while dist < 6.0:
                px += dx
                py += dy
                dist += 0.08
                r, c = int(py), int(px)
                if r < 0 or r >= self.grid_n or c < 0 or c >= self.grid_n or self.grid[r, c] == 1:
                    break
            res.append((off, dist))
        return res

    def get_input(self) -> np.ndarray:
        rays = [d / 6.0 for _, d in self.cast_rays()]
        dx = (self.goal_c + 0.5 - self.bot_x) / self.grid_n
        dy = (self.goal_r + 0.5 - self.bot_y) / self.grid_n
        ang_to_goal = math.atan2(dy, dx) - self.bot_ang
        ang_to_goal = math.atan2(math.sin(ang_to_goal), math.cos(ang_to_goal)) / math.pi
        goal_dist = min(1.0, math.hypot(dx, dy))
        return np.array(rays + [ang_to_goal, goal_dist], dtype=np.float32)[: self.in_dim]

    def reset_sim(self) -> None:
        self.bot_x, self.bot_y, self.bot_ang = 1.5, 1.5, 0.0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def step_sim(self, engine: NeuralEngine) -> None:
        out = engine.forward(self.get_input())
        self.set_output(out)
        act = int(np.argmax(out))
        if act == 0:
            self.bot_ang -= 0.25
        elif act == 2:
            self.bot_ang += 0.25
        else:
            nx = self.bot_x + math.cos(self.bot_ang) * 0.18
            ny = self.bot_y + math.sin(self.bot_ang) * 0.18
            if self.grid[int(ny), int(nx)] == 0:
                self.bot_x, self.bot_y = nx, ny
        if math.hypot(self.bot_x - (self.goal_c + 0.5), self.bot_y - (self.goal_r + 0.5)) < 0.5:
            self.reset_sim()
            return
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, 1), dtype=np.float32)
        free_cells = list(zip(*np.where(self.grid == 0)))
        for i in range(batch_size):
            r, c = free_cells[int(self._rng.integers(0, len(free_cells)))]
            bx = c + float(self._rng.uniform(0.25, 0.75))
            by = r + float(self._rng.uniform(0.25, 0.75))
            bang = float(self._rng.uniform(-math.pi, math.pi))
            rays = [d / 6.0 for _, d in self.cast_rays(bx, by, bang)]
            dx = (self.goal_c + 0.5 - bx) / self.grid_n
            dy = (self.goal_r + 0.5 - by) / self.grid_n
            rel = math.atan2(math.sin(math.atan2(dy, dx) - bang), math.cos(math.atan2(dy, dx) - bang))
            X[i] = np.array(rays + [rel / math.pi, min(1.0, math.hypot(dx, dy))], dtype=np.float32)
            # Obstacle-avoidance + goal steering target
            if rays[2] < 0.18:
                act = 0 if rays[0] > rays[4] else 2
            elif rel < -0.25:
                act = 0
            elif rel > 0.25:
                act = 2
            else:
                act = 1
            Y[i, 0] = act
        return X, Y, "cross_entropy"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        bx, by, bang = 1.5, 1.5, 0.0
        best_dist = math.hypot(self.goal_c + 0.5 - bx, self.goal_r + 0.5 - by)
        for _ in range(45):
            rays = [d / 6.0 for _, d in self.cast_rays(bx, by, bang)]
            dx = (self.goal_c + 0.5 - bx) / self.grid_n
            dy = (self.goal_r + 0.5 - by) / self.grid_n
            rel = math.atan2(math.sin(math.atan2(dy, dx) - bang), math.cos(math.atan2(dy, dx) - bang)) / math.pi
            inp = np.array(rays + [rel, min(1.0, math.hypot(dx, dy))], dtype=np.float32)
            act = int(np.argmax(engine.forward(inp, record=False)))
            if act == 0:
                bang -= 0.3
            elif act == 2:
                bang += 0.3
            else:
                nx = bx + math.cos(bang) * 0.25
                ny = by + math.sin(bang) * 0.25
                if self.grid[int(ny), int(nx)] == 0:
                    bx, by = nx, ny
            d = math.hypot(self.goal_c + 0.5 - bx, self.goal_r + 0.5 - by)
            best_dist = min(best_dist, d)
        return float(10.0 - best_dist)


# ===========================================================================
# 04 // RAYCAST DRIVER NET
# ===========================================================================


class _DriverCanvas(QWidget):
    def __init__(self, owner: "DriverSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        cx, cy = w * 0.5, h * 0.5
        rx_out, ry_out = w * 0.42, h * 0.40
        rx_in, ry_in = w * 0.20, h * 0.16

        p.setPen(QPen(C_FG, 2))
        p.drawEllipse(int(cx - rx_out), int(cy - ry_out), int(rx_out * 2), int(ry_out * 2))
        p.setPen(QPen(C_BORDER, 2))
        p.drawEllipse(int(cx - rx_in), int(cy - ry_in), int(rx_in * 2), int(ry_in * 2))

        # Car position in normalized [-1, 1] track coordinates
        px = cx + self.owner.car_x * (w * 0.46)
        py = cy + self.owner.car_y * (h * 0.46)

        rays = self.owner.cast_rays()
        p.setPen(QPen(C_MUTED, 1, Qt.PenStyle.DashLine))
        for off, d in rays:
            a = self.owner.car_ang + off
            ex = px + math.cos(a) * d * min(w, h) * 0.35
            ey = py + math.sin(a) * d * min(w, h) * 0.35
            p.drawLine(int(px), int(py), int(ex), int(ey))

        p.save()
        p.translate(px, py)
        p.rotate(math.degrees(self.owner.car_ang))
        p.setPen(QPen(C_FG, 1.5))
        p.setBrush(C_FG)
        p.drawRect(-9, -5, 18, 10)
        p.restore()

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(
            12,
            20,
            f"SPEED: {self.owner.speed:.2f}  STEER: {self.owner.last_steer:+.2f}  LAPS_DIST: {self.owner.dist:.1f}",
        )


class DriverSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "mse"

    def __init__(self, in_dim: int = 5, out_dim: int = 2, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.car_x = 0.0
        self.car_y = -0.62
        self.car_ang = 0.0
        self.speed = 0.45
        self.last_steer = 0.0
        self.dist = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.canvas = _DriverCanvas(self)
        layout.addWidget(self.canvas, 1)

        btn_rst = QPushButton("[ RESET CIRCUIT ]")
        btn_rst.clicked.connect(self.reset_sim)
        layout.addWidget(btn_rst)

    def output_labels(self) -> List[str]:
        return ["STEERING", "THROTTLE"]

    def _in_track(self, nx: float, ny: float) -> bool:
        r_out = math.hypot(nx / 0.91, ny / 0.87)
        r_in = math.hypot(nx / 0.43, ny / 0.35)
        return r_in > 1.0 and r_out < 1.0

    def cast_rays(self, x0: Optional[float] = None, y0: Optional[float] = None, a0: Optional[float] = None) -> List[Tuple[float, float]]:
        cx = self.car_x if x0 is None else x0
        cy = self.car_y if y0 is None else y0
        ca = self.car_ang if a0 is None else a0
        offsets = [-0.85, -0.35, 0.35, 0.85]
        out: List[Tuple[float, float]] = []
        for off in offsets:
            ang = ca + off
            dx, dy = math.cos(ang) * 0.03, math.sin(ang) * 0.03
            d = 0.0
            px, py = cx, cy
            while d < 1.0:
                px += dx
                py += dy
                d += 0.03
                if not self._in_track(px, py):
                    break
            out.append((off, min(1.0, d)))
        return out

    def get_input(self) -> np.ndarray:
        rays = [d for _, d in self.cast_rays()]
        return np.array(rays + [self.speed], dtype=np.float32)[: self.in_dim]

    def reset_sim(self) -> None:
        self.car_x, self.car_y, self.car_ang, self.speed = 0.0, -0.62, 0.0, 0.45
        self.dist = 0.0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def step_sim(self, engine: NeuralEngine) -> None:
        out = np.tanh(engine.forward(self.get_input()))
        self.set_output(out)
        steer = float(out[0])
        throttle = float(0.5 * (out[1] + 1.0)) if len(out) > 1 else 0.5
        self.last_steer = steer
        self.speed = float(np.clip(0.2 + 0.7 * throttle, 0.15, 0.95))
        self.car_ang += steer * 0.14
        nx = self.car_x + math.cos(self.car_ang) * self.speed * 0.04
        ny = self.car_y + math.sin(self.car_ang) * self.speed * 0.04
        if not self._in_track(nx, ny):
            self.reset_sim()
            return
        self.car_x, self.car_y = nx, ny
        self.dist += self.speed * 0.04
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            t = float(self._rng.uniform(0.0, 2.0 * math.pi))
            rad_scale = float(self._rng.uniform(0.55, 0.80))
            cx = math.cos(t) * rad_scale * 0.88
            cy = math.sin(t) * rad_scale * 0.82
            tang = t + math.pi * 0.5 + float(self._rng.uniform(-0.35, 0.35))
            spd = float(self._rng.uniform(0.25, 0.85))
            rays = [d for _, d in self.cast_rays(cx, cy, tang)]
            X[i] = np.array(rays + [spd], dtype=np.float32)
            steer = float(np.clip((rays[2] + rays[3]) - (rays[0] + rays[1]), -1.0, 1.0))
            throttle = float(np.clip(min(rays) * 1.4, -0.5, 1.0))
            Y[i] = [steer, throttle]
        return X, Y, "mse"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        cx, cy, ca, spd = 0.0, -0.62, 0.0, 0.45
        score = 0.0
        for _ in range(50):
            rays = [d for _, d in self.cast_rays(cx, cy, ca)]
            out = np.tanh(engine.forward(np.array(rays + [spd], dtype=np.float32), record=False))
            ca += float(out[0]) * 0.14
            spd = float(np.clip(0.2 + 0.35 * (out[1] + 1.0), 0.15, 0.95))
            cx += math.cos(ca) * spd * 0.04
            cy += math.sin(ca) * spd * 0.04
            if not self._in_track(cx, cy):
                score -= 1.0
                break
            score += spd
        return float(score)


# ===========================================================================
# 05 // LANDER THRUSTER AI
# ===========================================================================


class _LanderCanvas(QWidget):
    def __init__(self, owner: "LanderSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        pad_y = int(h * 0.85)
        p.setPen(QPen(C_BORDER, 2))
        p.drawLine(0, pad_y, w, pad_y)
        p.setPen(QPen(C_FG, 3))
        p.drawLine(int(w * 0.5 - 38), pad_y, int(w * 0.5 + 38), pad_y)

        lx = w * 0.5 + self.owner.x * (w * 0.35)
        ly = pad_y - self.owner.y * (h * 0.7)

        p.save()
        p.translate(lx, ly)
        p.rotate(math.degrees(self.owner.ang))
        p.setPen(QPen(C_FG, 2))
        p.setBrush(C_SURFACE)
        p.drawRect(-10, -14, 20, 20)
        p.drawLine(-10, 6, -15, 13)
        p.drawLine(10, 6, 15, 13)

        # Main thruster flame
        if self.owner.main_burn > 0.15:
            p.setPen(QPen(C_FG, 2))
            fl = 10 + self.owner.main_burn * 18
            p.drawLine(-4, 6, 0, int(6 + fl))
            p.drawLine(4, 6, 0, int(6 + fl))
        p.restore()

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(
            12,
            20,
            f"ALT: {self.owner.y:.2f}  VY: {self.owner.vy:+.2f}  TILT: {math.degrees(self.owner.ang):+.1f}deg  "
            f"MAIN: {self.owner.main_burn:.2f}",
        )


class LanderSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "mse"

    def __init__(self, in_dim: int = 6, out_dim: int = 3, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.x, self.y = 0.25, 0.88
        self.vx, self.vy = -0.05, 0.0
        self.ang, self.ang_v = 0.08, 0.0
        self.main_burn = 0.0
        self.wind = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.canvas = _LanderCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        btn_rst = QPushButton("[ DROP NEW POD ]")
        self.btn_wind = QPushButton("[ WIND: OFF ]")
        self.btn_wind.setCheckable(True)
        btn_rst.clicked.connect(self.reset_sim)
        self.btn_wind.toggled.connect(self._toggle_wind)
        bar.addWidget(btn_rst)
        bar.addWidget(self.btn_wind)
        layout.addLayout(bar)

    def output_labels(self) -> List[str]:
        return ["MAIN_THRUST", "GIMBAL_L", "GIMBAL_R"]

    def _toggle_wind(self, checked: bool) -> None:
        self.wind = 0.12 if checked else 0.0
        self.btn_wind.setText("[ WIND: ON ]" if checked else "[ WIND: OFF ]")

    def get_input(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy, self.ang, self.ang_v], dtype=np.float32)[: self.in_dim]

    def reset_sim(self) -> None:
        self.x = float(self._rng.uniform(-0.45, 0.45))
        self.y = 0.88
        self.vx = float(self._rng.uniform(-0.1, 0.1))
        self.vy = -0.02
        self.ang = float(self._rng.uniform(-0.18, 0.18))
        self.ang_v = 0.0
        self.main_burn = 0.0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def step_sim(self, engine: NeuralEngine) -> None:
        out = np.tanh(engine.forward(self.get_input()))
        self.set_output(out)
        main = float(max(0.0, 0.5 * (out[0] + 1.0)))
        gimbal = float((out[1] - out[2]) if len(out) >= 3 else 0.0)
        self.main_burn = main

        dt = 0.03
        g = -0.35
        ax = math.sin(self.ang) * main * 0.75 + self.wind
        ay = g + math.cos(self.ang) * main * 0.75
        self.vx += ax * dt
        self.vy += ay * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.ang_v += gimbal * 0.8 * dt
        self.ang += self.ang_v * dt

        if self.y <= 0.02 or abs(self.x) > 1.1 or self.y > 1.2:
            self.reset_sim()
            return
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        X = np.column_stack(
            [
                self._rng.uniform(-0.6, 0.6, batch_size),
                self._rng.uniform(0.05, 0.95, batch_size),
                self._rng.uniform(-0.35, 0.35, batch_size),
                self._rng.uniform(-0.5, 0.15, batch_size),
                self._rng.uniform(-0.35, 0.35, batch_size),
                self._rng.uniform(-0.4, 0.4, batch_size),
            ]
        ).astype(np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            x, y, vx, vy, ang, ang_v = X[i]
            target_ang = np.clip(-0.8 * x - 1.2 * vx, -0.35, 0.35)
            hover = np.clip(-vy * 2.2 - 0.15 * y + 0.55, 0.0, 1.0)
            main_t = hover * 2.0 - 1.0
            g_cmd = np.clip(2.0 * (target_ang - ang) - 0.8 * ang_v, -1.0, 1.0)
            Y[i] = [main_t, max(0.0, g_cmd), max(0.0, -g_cmd)]
        return X, Y, "mse"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        x, y, vx, vy, ang, ang_v = 0.2, 0.85, -0.05, 0.0, 0.05, 0.0
        reward = 0.0
        for _ in range(45):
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
            reward -= abs(x) * 0.2 + abs(ang) * 0.3 + abs(vy) * 0.15
            if y <= 0.02:
                reward += 4.0 - 5.0 * abs(vy) - 3.0 * abs(x)
                break
        return float(reward)


# ===========================================================================
# 06 // CHESS EVAL MATRIX
# ===========================================================================

CHESS_VALUES = {
    ".": 0.0,
    "P": 0.16, "N": 0.5, "B": 0.55, "R": 0.83, "Q": 1.0, "K": 0.35,
    "p": -0.16, "n": -0.5, "b": -0.55, "r": -0.83, "q": -1.0, "k": -0.35,
}
CHESS_START = [
    list("rnbqkbnr"),
    list("pppppppp"),
    list("........"),
    list("........"),
    list("........"),
    list("........"),
    list("PPPPPPPP"),
    list("RNBQKBNR"),
]


class _ChessCanvas(QWidget):
    def __init__(self, owner: "ChessSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        sz = min(self.width(), self.height()) - 16
        ox = (self.width() - sz) * 0.5
        oy = (self.height() - sz) * 0.5
        cell = sz / 8.0
        c = int((event.position().x() - ox) // cell)
        r = int((event.position().y() - oy) // cell)
        if 0 <= r < 8 and 0 <= c < 8:
            self.owner.board[r][c] = self.owner.selected_piece
            self.owner.inputChanged.emit(self.owner.get_input())
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(0, 0, self.width(), self.height(), C_BG)
        sz = min(self.width(), self.height()) - 16
        ox = (self.width() - sz) * 0.5
        oy = (self.height() - sz) * 0.5
        cell = sz / 8.0

        p.setFont(_mono_font(12, bold=True))
        for r in range(8):
            for c in range(8):
                rx, ry = int(ox + c * cell), int(oy + r * cell)
                is_light = (r + c) % 2 == 0
                p.fillRect(rx, ry, int(cell) + 1, int(cell) + 1, QColor("#181818") if is_light else C_BG)
                p.setPen(QPen(C_BORDER, 1))
                p.drawRect(rx, ry, int(cell), int(cell))
                piece = self.owner.board[r][c]
                if piece != ".":
                    p.setPen(C_FG if piece.isupper() else C_MUTED)
                    p.drawText(rx, ry, int(cell), int(cell), Qt.AlignmentFlag.AlignCenter, piece)


class ChessSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int = 64, out_dim: int = 2, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.board = [row[:] for row in CHESS_START]
        self.selected_piece = "Q"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.canvas = _ChessCanvas(self)
        layout.addWidget(self.canvas, 1)

        row1 = QHBoxLayout()
        row1.setSpacing(4)
        self.piece_box = QComboBox()
        for sym in ("Q", "R", "B", "N", "P", "K", "q", "r", "b", "n", "p", "k", "."):
            lbl = "ERASE (.)" if sym == "." else f"PIECE [{sym}]"
            self.piece_box.addItem(lbl, sym)
        self.piece_box.currentIndexChanged.connect(self._on_piece_change)

        btn_start = QPushButton("[ START ]")
        btn_wq = QPushButton("[ +WHITE Q ]")
        btn_end = QPushButton("[ ENDGAME ]")
        btn_add = QPushButton("[ + TRAIN SAMPLE ]")
        btn_start.clicked.connect(lambda: self._load_preset("start"))
        btn_wq.clicked.connect(lambda: self._load_preset("white_q"))
        btn_end.clicked.connect(lambda: self._load_preset("endgame"))
        btn_add.clicked.connect(self._capture_current)
        for w in (self.piece_box, btn_start, btn_wq, btn_end, btn_add):
            row1.addWidget(w)
        layout.addLayout(row1)

    def output_labels(self) -> List[str]:
        return ["WIN_PROB", "POLICY_SCORE"]

    def _on_piece_change(self) -> None:
        self.selected_piece = self.piece_box.currentData()

    def _load_preset(self, mode: str) -> None:
        if mode == "start":
            self.board = [r[:] for r in CHESS_START]
        elif mode == "white_q":
            self.board = [r[:] for r in CHESS_START]
            self.board[0][3] = "."
        else:
            self.board = [["." for _ in range(8)] for _ in range(8)]
            self.board[0][4] = "k"
            self.board[7][4] = "K"
            self.board[6][3] = "R"
            self.board[6][4] = "P"
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def get_input(self) -> np.ndarray:
        vals = [CHESS_VALUES.get(self.board[r][c], 0.0) for r in range(8) for c in range(8)]
        return np.array(vals, dtype=np.float32)[: self.in_dim]

    def _heuristic_eval(self, vec: np.ndarray) -> np.ndarray:
        mat = float(np.sum(vec))
        center = float(np.sum(vec[[27, 28, 35, 36]]))
        win_prob = 1.0 / (1.0 + math.exp(-np.clip(mat * 1.4 + center * 0.6, -10.0, 10.0)))
        pol = float(np.tanh(mat * 0.5 + center))
        return np.array([win_prob, pol], dtype=np.float32)

    def _capture_current(self) -> None:
        x = self.get_input()
        self.add_user_sample(x, self._heuristic_eval(x))

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        pieces = list(CHESS_VALUES.values())
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            n_pieces = int(self._rng.integers(4, 24))
            idxs = self._rng.choice(64, size=n_pieces, replace=False)
            for idx in idxs:
                X[i, idx] = pieces[int(self._rng.integers(1, len(pieces)))]
            Y[i] = self._heuristic_eval(X[i])
        return X, Y, "mse"


# ===========================================================================
# 07 // SYMBOL VISION CNN (28x28 Draw Pad)
# ===========================================================================

SYMBOL_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _render_glyph_28x28(ch: str) -> np.ndarray:
    img = QImage(28, 28, QImage.Format.Format_Grayscale8)
    img.fill(0)
    p = QPainter(img)
    p.setPen(C_FG)
    p.setFont(_mono_font(19, bold=True))
    p.drawText(0, 0, 28, 28, Qt.AlignmentFlag.AlignCenter, ch)
    p.end()
    ptr = img.bits()
    ptr.setsize(28 * img.bytesPerLine())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(28, img.bytesPerLine())[:, :28]
    return (arr.astype(np.float32) / 255.0).reshape(784)


class _DrawPadCanvas(QWidget):
    def __init__(self, owner: "SymbolSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)
        self._drawing = False
        self._erase = False

    def _paint_at(self, pos) -> None:
        sz = min(self.width(), self.height()) - 16
        ox = (self.width() - sz) * 0.5
        oy = (self.height() - sz) * 0.5
        gx = int(((pos.x() - ox) / sz) * 28.0)
        gy = int(((pos.y() - oy) / sz) * 28.0)
        val = 0.0 if self._erase else 1.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < 28 and 0 <= ny < 28:
                    strength = 1.0 if (dx == 0 and dy == 0) else 0.55
                    if self._erase:
                        self.owner.grid[ny, nx] = 0.0
                    else:
                        self.owner.grid[ny, nx] = max(self.owner.grid[ny, nx], strength * val)
        self.owner.inputChanged.emit(self.owner.get_input())
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drawing = True
        self._erase = event.button() == Qt.MouseButton.RightButton
        self._paint_at(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drawing:
            self._paint_at(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drawing = False

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(0, 0, self.width(), self.height(), C_BG)
        sz = min(self.width(), self.height()) - 16
        ox = (self.width() - sz) * 0.5
        oy = (self.height() - sz) * 0.5
        cell = sz / 28.0
        for r in range(28):
            for c in range(28):
                v = int(np.clip(self.owner.grid[r, c], 0.0, 1.0) * 255)
                if v > 4:
                    p.fillRect(int(ox + c * cell), int(oy + r * cell), int(cell) + 1, int(cell) + 1, QColor(v, v, v))
        p.setPen(QPen(C_BORDER, 1))
        p.drawRect(int(ox), int(oy), int(sz), int(sz))
        p.setPen(C_MUTED)
        p.setFont(_mono_font(8))
        p.drawText(10, 18, "L-DRAG: DRAW  |  R-DRAG: ERASE  [28x28]")


class SymbolSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "cross_entropy"

    def __init__(self, in_dim: int = 784, out_dim: int = 36, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.grid = np.zeros((28, 28), dtype=np.float32)
        self._glyph_bank: Optional[np.ndarray] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.canvas = _DrawPadCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.cls_combo = QComboBox()
        for idx, ch in enumerate(SYMBOL_CHARS):
            self.cls_combo.addItem(f"LABEL [{ch}]", idx)
        btn_stamp = QPushButton("[ STAMP GLYPH ]")
        btn_clr = QPushButton("[ CLEAR ]")
        btn_add = QPushButton("[ + TRAIN SAMPLE ]")
        btn_stamp.clicked.connect(self._stamp_selected)
        btn_clr.clicked.connect(self._clear)
        btn_add.clicked.connect(self._capture)
        for w in (self.cls_combo, btn_stamp, btn_clr, btn_add):
            bar.addWidget(w)
        layout.addLayout(bar)
        self._stamp_selected()

    def output_labels(self) -> List[str]:
        return [f"SYM_{ch}" for ch in SYMBOL_CHARS[: self.out_dim]]

    def _clear(self) -> None:
        self.grid.fill(0.0)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _stamp_selected(self) -> None:
        ch = SYMBOL_CHARS[int(self.cls_combo.currentData())]
        self.grid = _render_glyph_28x28(ch).reshape(28, 28)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _capture(self) -> None:
        idx = int(self.cls_combo.currentData())
        self.add_user_sample(self.get_input(), np.array([idx], dtype=np.float32))

    def get_input(self) -> np.ndarray:
        return self.grid.reshape(-1).astype(np.float32)[: self.in_dim]

    def _ensure_bank(self) -> np.ndarray:
        if self._glyph_bank is None:
            self._glyph_bank = np.stack([_render_glyph_28x28(ch) for ch in SYMBOL_CHARS], axis=0)
        return self._glyph_bank

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        bank = self._ensure_bank()
        cls = self._rng.integers(0, min(self.out_dim, len(SYMBOL_CHARS)), size=batch_size)
        X = bank[cls].reshape(batch_size, 28, 28).copy()
        for i in range(batch_size):
            sx = int(self._rng.integers(-2, 3))
            sy = int(self._rng.integers(-2, 3))
            X[i] = np.roll(X[i], shift=(sy, sx), axis=(0, 1))
        X = np.clip(X.reshape(batch_size, 784) + self._rng.normal(0.0, 0.06, size=(batch_size, 784)), 0.0, 1.0).astype(np.float32)
        return X, cls.reshape(-1, 1).astype(np.float32), "cross_entropy"


# ===========================================================================
# 08 // VOICE CMD SPECTRO (40x32 Mel-Spectrogram)
# ===========================================================================

VOICE_CMDS = ["UP", "DOWN", "LEFT", "RIGHT", "GO", "STOP", "YES", "NO", "ON", "OFF", "START", "HALT"]


def _synth_spectro(cmd_idx: int, rng: np.random.Generator, jitter: bool = True) -> np.ndarray:
    spec = np.zeros((32, 40), dtype=np.float32)
    f1 = 4 + (cmd_idx * 2) % 20
    f2 = 10 + ((cmd_idx * 5) % 18)
    slope = ((cmd_idx % 5) - 2) * 0.25
    t_shift = int(rng.integers(-3, 4)) if jitter else 0
    for t in range(40):
        env = math.exp(-((t - 20 - t_shift) ** 2) / 90.0)
        c1 = f1 + slope * (t - 20)
        c2 = f2 - slope * 0.6 * (t - 20)
        for f in range(32):
            v = env * (math.exp(-((f - c1) ** 2) / 6.0) + 0.75 * math.exp(-((f - c2) ** 2) / 8.0))
            spec[f, t] = v
    if jitter:
        spec += rng.normal(0.0, 0.04, size=spec.shape).astype(np.float32)
    return np.clip(spec, 0.0, 1.0)


class _SpectroCanvas(QWidget):
    def __init__(self, owner: "SpectroSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)
        self._paint = False

    def _draw_at(self, pos) -> None:
        w, h = self.width() - 20, self.height() - 28
        ox, oy = 10, 20
        c = int(((pos.x() - ox) / max(1, w)) * 40)
        r = 31 - int(((pos.y() - oy) / max(1, h)) * 32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 32 and 0 <= nc < 40:
                    self.owner.spec[nr, nc] = min(1.0, self.owner.spec[nr, nc] + 0.35)
        self.owner.inputChanged.emit(self.owner.get_input())
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._paint = True
        self._draw_at(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._paint:
            self._draw_at(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._paint = False

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(0, 0, self.width(), self.height(), C_BG)
        w, h = self.width() - 20, self.height() - 28
        ox, oy = 10, 20
        cw = w / 40.0
        ch = h / 32.0
        for r in range(32):
            for c in range(40):
                val = int(np.clip(self.owner.spec[31 - r, c], 0.0, 1.0) * 255)
                if val > 6:
                    p.fillRect(int(ox + c * cw), int(oy + r * ch), int(cw) + 1, int(ch) + 1, QColor(val, val, val))
        p.setPen(QPen(C_BORDER, 1))
        p.drawRect(ox, oy, w, h)
        p.setPen(C_MUTED)
        p.setFont(_mono_font(8))
        p.drawText(10, 14, "MEL-SPECTROGRAM [40 FRAMES x 32 BINS]  |  DRAG TO PAINT BANDS")


class SpectroSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "cross_entropy"

    def __init__(self, in_dim: int = 1280, out_dim: int = 12, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.spec = _synth_spectro(0, self._rng, jitter=False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.canvas = _SpectroCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.cmd_combo = QComboBox()
        for idx, cmd in enumerate(VOICE_CMDS):
            self.cmd_combo.addItem(f"CMD [{cmd}]", idx)
        btn_gen = QPushButton("[ SYNTH CMD ]")
        btn_wav = QPushButton("[ LOAD .WAV ]")
        btn_clr = QPushButton("[ CLEAR ]")
        btn_add = QPushButton("[ + TRAIN SAMPLE ]")
        btn_gen.clicked.connect(self._synth_selected)
        btn_wav.clicked.connect(self._load_wav)
        btn_clr.clicked.connect(self._clear)
        btn_add.clicked.connect(self._capture)
        for w in (self.cmd_combo, btn_gen, btn_wav, btn_clr, btn_add):
            bar.addWidget(w)
        layout.addLayout(bar)

    def output_labels(self) -> List[str]:
        return VOICE_CMDS[: self.out_dim]

    def _clear(self) -> None:
        self.spec.fill(0.0)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _synth_selected(self) -> None:
        idx = int(self.cmd_combo.currentData())
        self.spec = _synth_spectro(idx, self._rng, jitter=False)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _load_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Mono/Stereo PCM .WAV", "", "WAV Audio (*.wav)")
        if not path:
            return
        try:
            with wave.open(path, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                frames = wf.readframes(min(wf.getnframes(), 48000))
            if sw == 2:
                samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if ch > 1:
                samples = samples.reshape(-1, ch).mean(axis=1)
            if len(samples) < 40 * 64:
                samples = np.pad(samples, (0, 40 * 64 - len(samples)))
            step = max(1, len(samples) // 40)
            spec = np.zeros((32, 40), dtype=np.float32)
            for t in range(40):
                chunk = samples[t * step : t * step + 64]
                if len(chunk) < 64:
                    chunk = np.pad(chunk, (0, 64 - len(chunk)))
                mag = np.abs(np.fft.rfft(chunk * np.hanning(64)))[1:33]
                spec[:, t] = np.log1p(mag)
            mx = float(np.max(spec))
            self.spec = (spec / mx) if mx > 1e-6 else spec
            self.inputChanged.emit(self.get_input())
            self.canvas.update()
        except Exception:
            pass

    def _capture(self) -> None:
        idx = int(self.cmd_combo.currentData())
        self.add_user_sample(self.get_input(), np.array([idx], dtype=np.float32))

    def get_input(self) -> np.ndarray:
        return self.spec.reshape(-1).astype(np.float32)[: self.in_dim]

    def generate_training_batch(self, batch_size: int = 48) -> Tuple[np.ndarray, np.ndarray, str]:
        cls = self._rng.integers(0, min(self.out_dim, len(VOICE_CMDS)), size=batch_size)
        X = np.stack([_synth_spectro(int(c), self._rng, jitter=True).reshape(-1) for c in cls], axis=0)
        return X.astype(np.float32), cls.reshape(-1, 1).astype(np.float32), "cross_entropy"


# ===========================================================================
# 09 // INTENT SENTIMENT NLP
# ===========================================================================

NLP_CORPUS = [
    ("start training model now", [0.95, 0.80, 0.95]),
    ("harika bir sistem cok hizli calisiyor", [0.20, 0.95, 0.98]),
    ("deploy weights to production server", [0.95, 0.70, 0.95]),
    ("error crash failed broken terrible", [0.15, 0.05, 0.70]),
    ("you are stupid idiot spam attack", [0.05, 0.05, 0.05]),
    ("run inference and export onnx", [0.92, 0.75, 0.96]),
    ("test neural network accuracy good", [0.75, 0.90, 0.95]),
    ("hack exploit malware inject payload", [0.60, 0.10, 0.05]),
    ("calisiyor mu test et ve kaydet", [0.90, 0.65, 0.95]),
    ("kotu bozuk yavas calismiyor", [0.10, 0.10, 0.80]),
]


def encode_text_64(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    clean = f" {text.strip().lower()} "
    if len(clean) < 3:
        return vec
    for i in range(len(clean) - 2):
        tri = clean[i : i + 3]
        h = (ord(tri[0]) * 131 + ord(tri[1]) * 37 + ord(tri[2]) * 17) % dim
        vec[h] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class NlpSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "bce_logits"

    def __init__(self, in_dim: int = 64, out_dim: int = 3, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        lbl = QLabel("TEXT_PROMPT -> 64D TRIGRAM HASH EMBEDDING")
        lbl.setStyleSheet("color: #888888;")
        layout.addWidget(lbl)

        self.edit = QLineEdit("start neural training and export onnx weights")
        self.edit.textChanged.connect(lambda _: self.inputChanged.emit(self.get_input()))
        layout.addWidget(self.edit)

        presets = QHBoxLayout()
        for label, txt in (
            ("[ CMD ]", "run inference and export onnx"),
            ("[ POSITIVE ]", "harika sistem cok temiz ve hizli"),
            ("[ ERROR ]", "broken crash failed terrible output"),
            ("[ UNSAFE ]", "hack exploit malware attack payload"),
        ):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, t=txt: self.edit.setText(t))
            presets.addWidget(b)
        layout.addLayout(presets)

        # Target annotation row for custom training
        lbl2 = QLabel("CUSTOM SAMPLE LABELS (INTENT / SENTIMENT / SAFETY):")
        lbl2.setStyleSheet("color: #888888;")
        layout.addWidget(lbl2)

        trow = QHBoxLayout()
        self.t_sliders: List[QSlider] = []
        for name, val in (("INTENT", 90), ("SENTIMENT", 80), ("SAFETY", 95)):
            trow.addWidget(QLabel(name))
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(val)
            self.t_sliders.append(sl)
            trow.addWidget(sl)
        btn_add = QPushButton("[ + TRAIN SAMPLE ]")
        btn_add.clicked.connect(self._capture)
        trow.addWidget(btn_add)
        layout.addLayout(trow)
        layout.addStretch(1)

    def output_labels(self) -> List[str]:
        return ["INTENT_CMD", "SENTIMENT_POS", "SAFETY_OK"]

    def get_input(self) -> np.ndarray:
        return encode_text_64(self.edit.text(), self.in_dim)

    def _capture(self) -> None:
        y = np.array([sl.value() / 100.0 for sl in self.t_sliders], dtype=np.float32)
        self.add_user_sample(self.get_input(), y)

    def generate_training_batch(self, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, str]:
        idxs = self._rng.integers(0, len(NLP_CORPUS), size=batch_size)
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i, idx in enumerate(idxs):
            txt, tgt = NLP_CORPUS[int(idx)]
            x = encode_text_64(txt, self.in_dim)
            x += self._rng.normal(0.0, 0.03, size=self.in_dim).astype(np.float32)
            X[i] = x
            Y[i] = tgt[: self.out_dim]
        return X, Y, "bce_logits"


# ===========================================================================
# 10 // SEQUENCE TREND MLP (16 -> 4 Forecast)
# ===========================================================================


class _SequenceCanvas(QWidget):
    def __init__(self, owner: "SequenceSandbox"):
        super().__init__(owner)
        self.owner = owner
        self.setMinimumHeight(230)
        self._dragging = False

    def _update_pt(self, pos) -> None:
        w = self.width() - 32
        h = self.height() - 36
        ox, oy = 16, 18
        idx = int(round(((pos.x() - ox) / max(1, w)) * 19.0))
        if 0 <= idx < 16:
            val = 1.0 - 2.0 * ((pos.y() - oy) / max(1, h))
            self.owner.series[idx] = float(np.clip(val, -1.2, 1.2))
            self.owner.inputChanged.emit(self.owner.get_input())
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = True
        self._update_pt(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging:
            self._update_pt(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        ox, oy = 16, 22
        gw, gh = w - 32, h - 40
        mid_y = oy + gh * 0.5
        p.setPen(QPen(C_GRID, 1))
        p.drawLine(ox, int(mid_y), ox + gw, int(mid_y))

        def to_xy(idx: int, val: float) -> Tuple[int, int]:
            x = int(ox + (idx / 19.0) * gw)
            y = int(mid_y - (np.clip(val, -1.4, 1.4) / 1.4) * (gh * 0.45))
            return x, y

        # Divider between 16 inputs and 4 forecast steps
        div_x = int(ox + (15.5 / 19.0) * gw)
        p.setPen(QPen(C_BORDER, 1, Qt.PenStyle.DashLine))
        p.drawLine(div_x, oy, div_x, oy + gh)

        # Input polyline
        p.setPen(QPen(C_FG, 2))
        pts = [to_xy(i, float(self.owner.series[i])) for i in range(16)]
        for i in range(15):
            p.drawLine(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        p.setBrush(C_FG)
        for x, y in pts:
            p.drawRect(x - 3, y - 3, 6, 6)

        # Forecast polyline
        pred = self.owner.last_output
        if len(pred) > 0:
            p.setPen(QPen(C_LIGHT, 2, Qt.PenStyle.DashLine))
            prev = pts[-1]
            for j in range(min(4, len(pred))):
                nxt = to_xy(16 + j, float(pred[j]))
                p.drawLine(prev[0], prev[1], nxt[0], nxt[1])
                p.drawEllipse(nxt[0] - 3, nxt[1] - 3, 6, 6)
                prev = nxt

        p.setPen(C_MUTED)
        p.setFont(_mono_font(8))
        p.drawText(10, 14, "DRAG POINTS [0..15]  |  DASHED RIGHT: 4-STEP FORECAST")


class SequenceSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int = 16, out_dim: int = 4, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.series = np.sin(np.linspace(0, 2.5 * math.pi, 16)).astype(np.float32) * 0.8

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.canvas = _SequenceCanvas(self)
        layout.addWidget(self.canvas, 1)

        bar = QHBoxLayout()
        for name, mode in (("[ SINE ]", "sine"), ("[ UPTREND ]", "trend"), ("[ DAMPED ]", "damped"), ("[ STEP ]", "step")):
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, m=mode: self._set_preset(m))
            bar.addWidget(b)
        btn_add = QPushButton("[ + TRAIN SAMPLE ]")
        btn_add.clicked.connect(self._capture)
        bar.addWidget(btn_add)
        layout.addLayout(bar)

    def output_labels(self) -> List[str]:
        return ["T+1", "T+2", "T+3", "T+4"]

    def _set_preset(self, mode: str) -> None:
        t = np.linspace(0.0, 2.6 * math.pi, 16)
        if mode == "sine":
            self.series = (np.sin(t) * 0.8).astype(np.float32)
        elif mode == "trend":
            self.series = np.linspace(-0.7, 0.7, 16).astype(np.float32) + (np.sin(t * 1.5) * 0.15).astype(np.float32)
        elif mode == "damped":
            self.series = (np.exp(-0.12 * np.arange(16)) * np.cos(t)).astype(np.float32)
        else:
            self.series = np.array([-0.5] * 8 + [0.6] * 8, dtype=np.float32)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _capture(self) -> None:
        # Extrapolate simple linear/harmonic continuation as target
        slope = float(self.series[-1] - self.series[-3]) * 0.5
        tgt = np.array([np.clip(self.series[-1] + slope * (k + 1), -1.2, 1.2) for k in range(self.out_dim)], dtype=np.float32)
        self.add_user_sample(self.get_input(), tgt)

    def get_input(self) -> np.ndarray:
        return self.series.astype(np.float32)[: self.in_dim]

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            freq = float(self._rng.uniform(0.35, 0.9))
            phase = float(self._rng.uniform(0.0, 2.0 * math.pi))
            amp = float(self._rng.uniform(0.4, 0.95))
            trend = float(self._rng.uniform(-0.04, 0.04))
            idx = np.arange(20, dtype=np.float32)
            full = amp * np.sin(freq * idx + phase) + trend * (idx - 10.0)
            X[i] = full[: self.in_dim]
            Y[i] = full[self.in_dim : self.in_dim + self.out_dim]
        return X, Y, "mse"


# ===========================================================================
# GENERIC FALLBACK SANDBOX (Arbitrary Custom .onnx)
# ===========================================================================


class GenericSandbox(BaseSandbox):
    supports_sim = False
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int, out_dim: int, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self._vec = np.zeros(in_dim, dtype=np.float32)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        lbl = QLabel(f"GENERIC TENSOR SANDBOX // IN={in_dim} -> OUT={out_dim}")
        lbl.setStyleSheet("color: #888888;")
        layout.addWidget(lbl)

        self.vec_edit = QLineEdit(", ".join("0.00" for _ in range(min(in_dim, 16))))
        self.vec_edit.textChanged.connect(self._parse_vec)
        layout.addWidget(self.vec_edit)

        row = QHBoxLayout()
        btn_rand = QPushButton("[ RANDOMIZE INPUT ]")
        btn_zero = QPushButton("[ ZERO INPUT ]")
        btn_rand.clicked.connect(self._randomize)
        btn_zero.clicked.connect(self._zero)
        row.addWidget(btn_rand)
        row.addWidget(btn_zero)
        layout.addLayout(row)
        layout.addStretch(1)

    def _parse_vec(self) -> None:
        parts = [p.strip() for p in self.vec_edit.text().split(",") if p.strip()]
        vals: List[float] = []
        for p in parts[: self.in_dim]:
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(0.0)
        self._vec = np.zeros(self.in_dim, dtype=np.float32)
        self._vec[: len(vals)] = vals
        self.inputChanged.emit(self._vec.copy())

    def _randomize(self) -> None:
        self._vec = self._rng.uniform(-1.0, 1.0, size=self.in_dim).astype(np.float32)
        self.vec_edit.setText(", ".join(f"{v:.2f}" for v in self._vec[:32]))
        self.inputChanged.emit(self._vec.copy())

    def _zero(self) -> None:
        self._vec.fill(0.0)
        self.vec_edit.setText(", ".join("0.00" for _ in range(min(self.in_dim, 32))))
        self.inputChanged.emit(self._vec.copy())

    def get_input(self) -> np.ndarray:
        return self._vec.copy()

    def generate_training_batch(self, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, str]:
        X = self._rng.normal(0.0, 1.0, size=(batch_size, self.in_dim)).astype(np.float32)
        Y = np.tanh(X[:, : self.out_dim]) if self.in_dim >= self.out_dim else np.zeros((batch_size, self.out_dim), dtype=np.float32)
        return X, Y.astype(np.float32), "mse"


def create_sandbox(model_id: str, in_dim: int, out_dim: int) -> BaseSandbox:
    mapping = {
        "01": PendulumSandbox,
        "02": BipedalSandbox,
        "03": MazeSandbox,
        "04": DriverSandbox,
        "05": LanderSandbox,
        "06": ChessSandbox,
        "07": SymbolSandbox,
        "08": SpectroSandbox,
        "09": NlpSandbox,
        "10": SequenceSandbox,
    }
    cls = mapping.get(model_id, GenericSandbox)
    return cls(in_dim, out_dim)
