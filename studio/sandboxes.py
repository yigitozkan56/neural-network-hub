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
from .onnx_codec import OnnxMLPModel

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
        # Stabilizing LQR/PD policy target mapped through atanh so tanh(out[0]) yields full torque
        u = np.clip(2.6 * X[:, 2] + 0.85 * X[:, 3] + 0.18 * X[:, 0] + 0.32 * X[:, 1], -0.92, 0.92)
        tgt = np.arctanh(u).astype(np.float32)
        return X, tgt.reshape(-1, 1), "mse"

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
        self.setMinimumHeight(240)
        self.cam_yaw = -0.68
        self.cam_pitch = 0.38
        self.cam_dist = 4.6
        self.auto_orbit = False
        self._dragging = False
        self._last_pos = None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = True
        self._last_pos = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging and self._last_pos is not None:
            dx = event.position().x() - self._last_pos.x()
            dy = event.position().y() - self._last_pos.y()
            self._last_pos = event.position()
            self.cam_yaw += dx * 0.012
            self.cam_pitch = float(np.clip(self.cam_pitch + dy * 0.010, 0.08, 1.25))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False
        self._last_pos = None

    def _project(
        self,
        wx: float,
        wy: float,
        wz: float,
        target: Tuple[float, float, float],
        w: int,
        h: int,
    ) -> Optional[Tuple[float, float, float]]:
        rx = wx - target[0]
        ry = wy - target[1]
        rz = wz - target[2]

        cy, sy = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        x1 = rx * cy - rz * sy
        z1 = rx * sy + rz * cy

        cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
        y2 = ry * cp - z1 * sp
        z2 = ry * sp + z1 * cp

        cam_z = z2 + self.cam_dist
        if cam_z <= 0.35:
            return None
        focal = min(w, h) * 1.15
        sx = w * 0.5 + (x1 / cam_z) * focal
        sy_px = h * 0.52 - (y2 / cam_z) * focal
        return sx, sy_px, cam_z

    def _rot_body(self, lx: float, ly: float, lz: float, pitch: float, roll: float, yaw: float) -> Tuple[float, float, float]:
        # Roll around X, Pitch around Z, Yaw around Y
        cr, sr = math.cos(roll), math.sin(roll)
        y1 = ly * cr - lz * sr
        z1 = ly * sr + lz * cr

        cp, sp = math.cos(pitch), math.sin(pitch)
        x2 = lx * cp + z1 * 0.0 - y1 * sp
        y2 = lx * sp + y1 * cp

        cy, sy = math.cos(yaw), math.sin(yaw)
        wx = x2 * cy + z1 * sy
        wz = -x2 * sy + z1 * cy
        return wx, y2, wz

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, C_BG)

        px, py, pz = self.owner.pos_x, self.owner.pos_y, self.owner.pos_z
        ground_here = self.owner.terrain_height(px, pz)
        target = (px, ground_here + 0.65, pz)

        def proj(pt: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
            return self._project(pt[0], pt[1], pt[2], target, w, h)

        def draw_seg(a: Tuple[float, float, float], b: Tuple[float, float, float], pen: QPen) -> None:
            pa = proj(a)
            pb = proj(b)
            if pa and pb:
                p.setPen(pen)
                p.drawLine(int(pa[0]), int(pa[1]), int(pb[0]), int(pb[1]))

        # 1. 3D Undulating Wireframe Terrain Grid around walker
        gx0 = math.floor(px / 0.7) * 0.7
        gz0 = math.floor(pz / 0.7) * 0.7
        span_x = [gx0 + i * 0.7 for i in range(-5, 7)]
        span_z = [gz0 + j * 0.7 for j in range(-4, 5)]
        grid_pts = [
            [(gx, self.owner.terrain_height(gx, gz), gz) for gz in span_z]
            for gx in span_x
        ]

        p.setPen(QPen(QColor("#222222"), 1))
        for i in range(len(span_x)):
            for j in range(len(span_z)):
                if i + 1 < len(span_x):
                    draw_seg(grid_pts[i][j], grid_pts[i + 1][j], QPen(QColor("#242424"), 1))
                if j + 1 < len(span_z):
                    draw_seg(grid_pts[i][j], grid_pts[i][j + 1], QPen(QColor("#242424"), 1))

        # Centerline corridor guide along z = 0
        for i in range(len(span_x) - 1):
            c_a = (span_x[i], self.owner.terrain_height(span_x[i], 0.0) + 0.01, 0.0)
            c_b = (span_x[i + 1], self.owner.terrain_height(span_x[i + 1], 0.0) + 0.01, 0.0)
            draw_seg(c_a, c_b, QPen(QColor("#555555"), 1.2, Qt.PenStyle.DashLine))

        # 2. 3D Footstep Ground Trail
        trail = self.owner.trail
        if len(trail) >= 2:
            for idx in range(len(trail) - 1):
                shade = int(70 + (idx / max(1, len(trail) - 1)) * 140)
                draw_seg(trail[idx], trail[idx + 1], QPen(QColor(shade, shade, shade), 1.5))

        # 3. 3D Articulated Humanoid Walker
        pitch, roll, yaw = self.owner.pitch, self.owner.roll, self.owner.yaw

        def body_pt(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
            dx, dy, dz = self._rot_body(lx, ly, lz, pitch, roll, yaw)
            return (px + dx, py + dy, pz + dz)

        pelvis_l = body_pt(0.0, 0.0, -0.18)
        pelvis_r = body_pt(0.0, 0.0, +0.18)
        chest = body_pt(0.0, 0.56, 0.0)
        sh_l = body_pt(0.0, 0.52, -0.24)
        sh_r = body_pt(0.0, 0.52, +0.24)
        head = body_pt(0.0, 0.74, 0.0)

        # Ground shadow ring directly beneath pelvis
        shadow_p = proj((px, ground_here + 0.02, pz))
        if shadow_p:
            sr = max(6, int(26 / shadow_p[2]))
            p.setPen(QPen(C_MID, 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(int(shadow_p[0] - sr), int(shadow_p[1] - sr * 0.55), sr * 2, int(sr * 1.1))

        # Pelvis, spine, shoulders, and counter-swinging arms
        draw_seg(pelvis_l, pelvis_r, QPen(C_FG, 2.4))
        draw_seg((px, py, pz), chest, QPen(C_FG, 3.2))
        draw_seg(sh_l, sh_r, QPen(C_FG, 2.2))

        arm_sw = 0.38 * math.sin(self.owner.phase)
        hand_l = body_pt(-0.36 * math.sin(arm_sw), 0.16, -0.28)
        hand_r = body_pt(0.36 * math.sin(arm_sw), 0.16, +0.28)
        draw_seg(sh_l, hand_l, QPen(C_LIGHT, 1.8))
        draw_seg(sh_r, hand_r, QPen(C_FG, 1.8))

        head_p = proj(head)
        if head_p:
            hr = max(4, int(18 / head_p[2]))
            p.setPen(QPen(C_FG, 1.8))
            p.setBrush(C_SURFACE)
            p.drawRect(int(head_p[0] - hr), int(head_p[1] - hr), hr * 2, hr * 2)

        # Two 3D legs driven by network outputs (6 torques)
        torques = self.owner.last_output
        for idx, (col, base_shift, z_off) in enumerate(((C_FG, 0.0, -0.18), (C_MUTED, math.pi, +0.18))):
            h_ang = float(np.clip(torques[idx * 3] if len(torques) > idx * 3 else 0.0, -0.9, 0.9))
            k_ang = float(np.clip(torques[idx * 3 + 1] if len(torques) > idx * 3 + 1 else 0.3, -0.9, 0.9))
            a_ang = float(np.clip(torques[idx * 3 + 2] if len(torques) > idx * 3 + 2 else 0.0, -0.7, 0.7))

            theta_h = 0.42 * math.sin(self.owner.phase + base_shift) + h_ang * 0.48
            theta_k = max(0.08, 0.55 * math.cos(self.owner.phase + base_shift) + 0.55 + k_ang * 0.40)

            hip = body_pt(0.0, 0.0, z_off)
            kx = math.sin(theta_h) * 0.46
            ky = -math.cos(theta_h) * 0.46
            ax = kx + math.sin(theta_h - theta_k) * 0.46
            ay = ky - math.cos(theta_h - theta_k) * 0.46
            fx = ax + math.cos(a_ang * 0.6) * 0.16
            fy = ay + math.sin(a_ang * 0.6) * 0.05

            knee = body_pt(kx, ky, z_off)
            ankle = body_pt(ax, ay, z_off)
            foot = body_pt(fx, fy, z_off)

            pen_leg = QPen(col, 3.0 if idx == 0 else 2.2)
            draw_seg(hip, knee, pen_leg)
            draw_seg(knee, ankle, pen_leg)
            draw_seg(ankle, foot, QPen(col, 2.4))

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        p.drawText(
            10,
            18,
            f"3D POS: ({px:+.1f}, {py:+.2f}, {pz:+.1f})  DIST: {self.owner.distance:.2f}m  "
            f"P/R: {math.degrees(pitch):+.1f}/{math.degrees(roll):+.1f}deg  ALIVE: {self.owner.alive_steps}",
        )
        p.setPen(C_MUTED)
        p.drawText(10, h - 10, "DRAG TO ORBIT 3D CAMERA  |  DASHED: CORRIDOR Z=0")


class BipedalSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = True
    default_loss = "mse"

    def __init__(self, in_dim: int = 14, out_dim: int = 6, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.roughness = 0.45
        self.phase = 0.0
        self.pos_x = 0.0
        self.pos_y = 0.92
        self.pos_z = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.speed = 0.5
        self.pitch = 0.04
        self.roll = -0.03
        self.yaw = 0.0
        self.pitch_v = 0.0
        self.roll_v = 0.0
        self.distance = 0.0
        self.alive_steps = 0
        self.trail: List[Tuple[float, float, float]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.canvas = _BipedalCanvas(self)
        layout.addWidget(self.canvas, 1)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        lbl = QLabel("3D_HILLS")
        self.slope_slider = QSlider(Qt.Orientation.Horizontal)
        self.slope_slider.setRange(0, 100)
        self.slope_slider.setValue(45)
        self.slope_slider.valueChanged.connect(self._on_roughness)
        btn_push = QPushButton("[ PUSH 3D ]")
        btn_orbit = QPushButton("[ ORBIT ]")
        btn_orbit.setCheckable(True)
        btn_rst = QPushButton("[ RESET 3D ]")
        btn_push.clicked.connect(self._impulse_3d)
        btn_orbit.toggled.connect(self._toggle_orbit)
        btn_rst.clicked.connect(self.reset_sim)
        ctrl.addWidget(lbl)
        ctrl.addWidget(self.slope_slider, 1)
        ctrl.addWidget(btn_push)
        ctrl.addWidget(btn_orbit)
        ctrl.addWidget(btn_rst)
        layout.addLayout(ctrl)

    def output_labels(self) -> List[str]:
        return ["L_HIP", "L_KNEE", "L_ANKLE", "R_HIP", "R_KNEE", "R_ANKLE"]

    def terrain_height(self, x: float, z: float) -> float:
        amp = 0.28 * self.roughness
        return amp * (math.sin(0.55 * x) * math.cos(0.45 * z) + 0.45 * math.sin(0.95 * x + 0.6 * z))

    def terrain_grad(self, x: float, z: float) -> Tuple[float, float]:
        amp = 0.28 * self.roughness
        dh_dx = amp * (0.55 * math.cos(0.55 * x) * math.cos(0.45 * z) + 0.45 * 0.95 * math.cos(0.95 * x + 0.6 * z))
        dh_dz = amp * (-0.45 * math.sin(0.55 * x) * math.sin(0.45 * z) + 0.45 * 0.6 * math.cos(0.95 * x + 0.6 * z))
        return dh_dx, dh_dz

    def _on_roughness(self, v: int) -> None:
        self.roughness = float(v) / 100.0
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _toggle_orbit(self, checked: bool) -> None:
        self.canvas.auto_orbit = checked

    def _impulse_3d(self) -> None:
        self.pitch_v += float(self._rng.uniform(-0.85, 0.85))
        self.roll_v += float(self._rng.uniform(-0.85, 0.85))
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def get_input(self) -> np.ndarray:
        gh = self.terrain_height(self.pos_x, self.pos_z)
        sx, sz = self.terrain_grad(self.pos_x, self.pos_z)
        clearance = self.pos_y - gh
        yaw_err = math.atan2(math.sin(-self.yaw), math.cos(-self.yaw)) / math.pi
        lat_err = float(np.clip(self.pos_z / 3.0, -1.0, 1.0))
        vec = np.array(
            [
                math.sin(self.phase),
                math.cos(self.phase),
                clearance,
                self.vy,
                self.vx,
                self.vz,
                self.pitch,
                self.roll,
                self.pitch_v,
                self.roll_v,
                sx,
                sz,
                yaw_err,
                lat_err,
            ],
            dtype=np.float32,
        )
        return vec[: self.in_dim]

    def reset_sim(self) -> None:
        self.phase = 0.0
        self.pos_x = 0.0
        self.pos_z = 0.0
        self.pos_y = self.terrain_height(0.0, 0.0) + 0.92
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.speed = 0.5
        self.pitch = float(self._rng.uniform(-0.08, 0.08))
        self.roll = float(self._rng.uniform(-0.08, 0.08))
        self.yaw = 0.0
        self.pitch_v = 0.0
        self.roll_v = 0.0
        self.distance = 0.0
        self.alive_steps = 0
        self.trail.clear()
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _physics_step_3d(
        self,
        pos_x: float,
        pos_y: float,
        pos_z: float,
        vx: float,
        vy: float,
        vz: float,
        speed: float,
        pitch: float,
        roll: float,
        yaw: float,
        pitch_v: float,
        roll_v: float,
        phase: float,
        action_6d: np.ndarray,
    ) -> Tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, bool]:
        dt = 0.04
        a = np.tanh(action_6d)
        l_hip, l_knee, l_ank = float(a[0]), float(a[1]), float(a[2])
        r_hip, r_knee, r_ank = float(a[3]), float(a[4]), float(a[5])

        pitch_ctrl = 0.5 * (l_hip + r_hip)
        roll_ctrl = 0.5 * (l_ank - r_ank)
        steer_ctrl = 0.5 * (l_ank + r_ank)
        gait_swing = 0.5 * (l_hip - r_hip)
        knee_drive = l_knee * max(0.0, math.cos(phase)) + r_knee * max(0.0, -math.cos(phase))

        sx, sz = self.terrain_grad(pos_x, pos_z)
        pitch_acc = 4.2 * math.sin(pitch) - 6.8 * pitch_ctrl - 1.2 * pitch_v + 1.4 * sx
        roll_acc = 4.2 * math.sin(roll) - 6.8 * roll_ctrl - 1.2 * roll_v + 1.4 * sz

        pitch_v = float(np.clip(pitch_v + pitch_acc * dt, -5.0, 5.0))
        roll_v = float(np.clip(roll_v + roll_acc * dt, -5.0, 5.0))
        pitch += pitch_v * dt
        roll += roll_v * dt

        stride_align = max(0.0, gait_swing * math.sin(phase)) + 0.6 * max(0.0, knee_drive)
        target_speed = 1.65 * min(1.0, stride_align / 0.65)
        speed += (target_speed - speed) * 0.20

        yaw += steer_ctrl * 0.9 * dt
        vx = speed * math.cos(yaw)
        vz = speed * math.sin(yaw)
        pos_x += vx * dt
        pos_z += vz * dt

        gh = self.terrain_height(pos_x, pos_z)
        target_y = gh + 0.92 + 0.04 * abs(math.sin(phase))
        vy = (target_y - pos_y) * 4.5 + 0.12 * (knee_drive - 0.35)
        pos_y += vy * dt
        phase = (phase + 0.16) % (2.0 * math.pi)

        clearance = pos_y - gh
        done = abs(pitch) > 0.72 or abs(roll) > 0.72 or clearance < 0.35
        return pos_x, pos_y, pos_z, vx, vy, vz, speed, pitch, roll, yaw, pitch_v, roll_v, phase, speed * dt, done

    def step_sim(self, engine: NeuralEngine) -> None:
        out = np.tanh(engine.forward(self.get_input()))
        self.set_output(out)
        (
            self.pos_x,
            self.pos_y,
            self.pos_z,
            self.vx,
            self.vy,
            self.vz,
            self.speed,
            self.pitch,
            self.roll,
            self.yaw,
            self.pitch_v,
            self.roll_v,
            self.phase,
            step_dist,
            done,
        ) = self._physics_step_3d(
            self.pos_x,
            self.pos_y,
            self.pos_z,
            self.vx,
            self.vy,
            self.vz,
            self.speed,
            self.pitch,
            self.roll,
            self.yaw,
            self.pitch_v,
            self.roll_v,
            self.phase,
            out,
        )
        if done:
            self.reset_sim()
            return
        self.distance += step_dist
        self.alive_steps += 1
        gh = self.terrain_height(self.pos_x, self.pos_z)
        self.trail.append((self.pos_x, gh + 0.02, self.pos_z))
        if len(self.trail) > 36:
            self.trail.pop(0)
        if self.canvas.auto_orbit:
            self.canvas.cam_yaw += 0.015
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        ph = self._rng.uniform(0.0, 2.0 * math.pi, batch_size).astype(np.float32)
        clearance = self._rng.uniform(0.75, 1.05, batch_size).astype(np.float32)
        vy = self._rng.uniform(-0.35, 0.35, batch_size).astype(np.float32)
        vx = self._rng.uniform(0.0, 1.8, batch_size).astype(np.float32)
        vz = self._rng.uniform(-0.6, 0.6, batch_size).astype(np.float32)
        pitch = self._rng.uniform(-0.45, 0.45, batch_size).astype(np.float32)
        roll = self._rng.uniform(-0.45, 0.45, batch_size).astype(np.float32)
        pitch_v = self._rng.uniform(-1.5, 1.5, batch_size).astype(np.float32)
        roll_v = self._rng.uniform(-1.5, 1.5, batch_size).astype(np.float32)
        sx = self._rng.uniform(-0.32, 0.32, batch_size).astype(np.float32)
        sz = self._rng.uniform(-0.32, 0.32, batch_size).astype(np.float32)
        yaw_err = self._rng.uniform(-0.55, 0.55, batch_size).astype(np.float32)
        lat_err = self._rng.uniform(-0.85, 0.85, batch_size).astype(np.float32)

        sin_ph = np.sin(ph)
        cos_ph = np.cos(ph)
        X = np.column_stack(
            [
                sin_ph,
                cos_ph,
                clearance,
                vy,
                vx,
                vz,
                pitch,
                roll,
                pitch_v,
                roll_v,
                sx,
                sz,
                yaw_err,
                lat_err,
            ]
        ).astype(np.float32)[:, : self.in_dim]

        pitch_tgt = np.clip(1.35 * pitch + 0.42 * pitch_v + 0.35 * sx, -0.45, 0.45)
        roll_tgt = np.clip(1.35 * roll + 0.42 * roll_v + 0.35 * sz, -0.45, 0.45)
        steer_tgt = np.clip(0.85 * yaw_err - 0.35 * lat_err, -0.40, 0.40)
        gait_tgt = 0.60 * sin_ph

        raw_y = np.column_stack(
            [
                gait_tgt + pitch_tgt,
                0.72 * np.maximum(0.0, cos_ph),
                steer_tgt + roll_tgt,
                -gait_tgt + pitch_tgt,
                0.72 * np.maximum(0.0, -cos_ph),
                steer_tgt - roll_tgt,
            ]
        ).astype(np.float32)
        Y = np.arctanh(np.clip(raw_y[:, : self.out_dim], -0.92, 0.92)).astype(np.float32)
        return X, Y, "mse"

    def evaluate_rl_episode(self, engine: NeuralEngine) -> float:
        px, pz = 0.0, 0.0
        py = self.terrain_height(0.0, 0.0) + 0.92
        vx, vy, vz, spd = 0.0, 0.0, 0.0, 0.5
        pitch, roll, yaw = 0.08, -0.06, 0.0
        pv, rv, ph = 0.0, 0.0, 0.0
        score = 0.0
        for _ in range(180):
            gh = self.terrain_height(px, pz)
            sx, sz = self.terrain_grad(px, pz)
            yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw)) / math.pi
            lat_err = float(np.clip(pz / 3.0, -1.0, 1.0))
            inp = np.array(
                [math.sin(ph), math.cos(ph), py - gh, vy, vx, vz, pitch, roll, pv, rv, sx, sz, yaw_err, lat_err],
                dtype=np.float32,
            )[: self.in_dim]
            out = engine.forward(inp, record=False)
            px, py, pz, vx, vy, vz, spd, pitch, roll, yaw, pv, rv, ph, dstep, done = self._physics_step_3d(
                px, py, pz, vx, vy, vz, spd, pitch, roll, yaw, pv, rv, ph, out
            )
            score += dstep * 1.6 - 0.15 * (abs(pitch) + abs(roll)) - 0.05 * abs(pz)
            if done:
                score -= 2.0
                break
        return float(score)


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
            elif rays[1] < 0.14:
                act = 2
            elif rays[3] < 0.14:
                act = 0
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
            rad_scale = float(self._rng.uniform(0.55, 0.82))
            cx = math.cos(t) * rad_scale * 0.88
            cy = math.sin(t) * rad_scale * 0.82
            tang = t + math.pi * 0.5 + float(self._rng.uniform(-0.42, 0.42))
            spd = float(self._rng.uniform(0.25, 0.85))
            rays = [d for _, d in self.cast_rays(cx, cy, tang)]
            X[i] = np.array(rays + [spd], dtype=np.float32)[: self.in_dim]
            steer = float(np.clip(1.4 * ((rays[2] + rays[3]) - (rays[0] + rays[1])), -0.92, 0.92))
            throttle = float(np.clip(min(rays) * 1.4, -0.45, 0.92))
            Y[i] = [math.atanh(steer), math.atanh(throttle)]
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
        x, y, vx, vy, ang, ang_v = [X[:, k] for k in range(6)]
        target_ang = np.clip(-0.8 * x - 1.2 * vx, -0.35, 0.35)
        hover = np.clip(-vy * 2.2 - 0.15 * y + 0.55, 0.0, 1.0)
        main_t = np.clip(hover * 2.0 - 1.0, -0.92, 0.92)
        g_cmd = np.clip(2.0 * (target_ang - ang) - 0.8 * ang_v, -0.92, 0.92)
        Y = np.column_stack(
            [
                np.arctanh(main_t),
                np.arctanh(np.maximum(0.0, g_cmd)),
                np.arctanh(np.maximum(0.0, -g_cmd)),
            ]
        ).astype(np.float32)
        return X[:, : self.in_dim], Y[:, : self.out_dim], "mse"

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
        sz = min(self.width(), self.height()) - 28
        ox = (self.width() - sz) * 0.5
        oy = 22.0 + (self.height() - 22.0 - sz) * 0.5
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
        sz = min(self.width(), self.height()) - 28
        ox = (self.width() - sz) * 0.5
        oy = 22.0 + (self.height() - 22.0 - sz) * 0.5
        cell = sz / 8.0

        last = self.owner.last_move
        p.setFont(_mono_font(12, bold=True))
        for r in range(8):
            for c in range(8):
                rx, ry = int(ox + c * cell), int(oy + r * cell)
                is_light = (r + c) % 2 == 0
                bg = QColor("#181818") if is_light else C_BG
                if last is not None and ((r, c) == (last[0], last[1]) or (r, c) == (last[2], last[3])):
                    bg = QColor("#303030")
                p.fillRect(rx, ry, int(cell) + 1, int(cell) + 1, bg)
                border_col = C_FG if (last is not None and (r, c) == (last[2], last[3])) else C_BORDER
                p.setPen(QPen(border_col, 1))
                p.drawRect(rx, ry, int(cell), int(cell))
                piece = self.owner.board[r][c]
                if piece != ".":
                    p.setPen(C_FG if piece.isupper() else C_MUTED)
                    p.drawText(rx, ry, int(cell), int(cell), Qt.AlignmentFlag.AlignCenter, piece)

        p.setPen(C_LIGHT)
        p.setFont(_mono_font(8))
        side = "WHITE" if self.owner.turn == "W" else "BLACK"
        p.drawText(
            10,
            15,
            f"TURN: {side}  |  MOVE: {self.owner.move_count:02d}  |  STATUS: {self.owner.sim_status}",
        )


class ChessSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int = 64, out_dim: int = 2, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.board = [row[:] for row in CHESS_START]
        self.selected_piece = "Q"
        self.turn = "W"
        self.move_count = 0
        self.last_move: Optional[Tuple[int, int, int, int]] = None
        self.sim_status = "AI_SELF_PLAY_READY"
        self._sim_tick_div = 0
        self._engine_ref: Optional[NeuralEngine] = None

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
        btn_step = QPushButton("[ STEP MOVE ]")
        btn_add = QPushButton("[ + TRAIN ]")
        btn_start.clicked.connect(lambda: self._load_preset("start"))
        btn_wq.clicked.connect(lambda: self._load_preset("white_q"))
        btn_end.clicked.connect(lambda: self._load_preset("endgame"))
        btn_step.clicked.connect(self._manual_step_move)
        btn_add.clicked.connect(self._capture_current)
        for w in (self.piece_box, btn_start, btn_wq, btn_end, btn_step, btn_add):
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
        self.turn = "W"
        self.move_count = 0
        self.last_move = None
        self.sim_status = f"PRESET_{mode.upper()}"
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def reset_sim(self) -> None:
        self._load_preset("start")

    def get_input(self) -> np.ndarray:
        vals = [CHESS_VALUES.get(self.board[r][c], 0.0) for r in range(8) for c in range(8)]
        return np.array(vals, dtype=np.float32)[: self.in_dim]

    def _board_to_vec(self, board: List[List[str]]) -> np.ndarray:
        vals = [CHESS_VALUES.get(board[r][c], 0.0) for r in range(8) for c in range(8)]
        return np.array(vals, dtype=np.float32)[: self.in_dim]

    def _generate_moves(self, board: List[List[str]], side: str) -> List[Tuple[int, int, int, int]]:
        moves: List[Tuple[int, int, int, int]] = []
        is_white = side == "W"
        for r in range(8):
            for c in range(8):
                pc = board[r][c]
                if pc == ".":
                    continue
                if is_white and not pc.isupper():
                    continue
                if not is_white and not pc.islower():
                    continue
                kind = pc.upper()
                if kind == "P":
                    dr = -1 if is_white else 1
                    nr = r + dr
                    if 0 <= nr < 8 and board[nr][c] == ".":
                        moves.append((r, c, nr, c))
                        start_r = 6 if is_white else 1
                        nr2 = r + 2 * dr
                        if r == start_r and 0 <= nr2 < 8 and board[nr2][c] == ".":
                            moves.append((r, c, nr2, c))
                    for dc in (-1, 1):
                        nc = c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8:
                            tgt = board[nr][nc]
                            if tgt != "." and (tgt.islower() if is_white else tgt.isupper()):
                                moves.append((r, c, nr, nc))
                elif kind == "N":
                    for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 8 and 0 <= nc < 8:
                            tgt = board[nr][nc]
                            if tgt == "." or (tgt.islower() if is_white else tgt.isupper()):
                                moves.append((r, c, nr, nc))
                elif kind == "K":
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < 8 and 0 <= nc < 8:
                                tgt = board[nr][nc]
                                if tgt == "." or (tgt.islower() if is_white else tgt.isupper()):
                                    moves.append((r, c, nr, nc))
                else:
                    dirs = []
                    if kind in ("B", "Q"):
                        dirs.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
                    if kind in ("R", "Q"):
                        dirs.extend([(-1, 0), (1, 0), (0, -1), (0, 1)])
                    for dr, dc in dirs:
                        nr, nc = r + dr, c + dc
                        while 0 <= nr < 8 and 0 <= nc < 8:
                            tgt = board[nr][nc]
                            if tgt == ".":
                                moves.append((r, c, nr, nc))
                            else:
                                if tgt.islower() if is_white else tgt.isupper():
                                    moves.append((r, c, nr, nc))
                                break
                            nr += dr
                            nc += dc
        return moves

    def _apply_move(self, board: List[List[str]], mv: Tuple[int, int, int, int]) -> List[List[str]]:
        r1, c1, r2, c2 = mv
        nb = [row[:] for row in board]
        pc = nb[r1][c1]
        nb[r1][c1] = "."
        if pc == "P" and r2 == 0:
            pc = "Q"
        elif pc == "p" and r2 == 7:
            pc = "q"
        nb[r2][c2] = pc
        return nb

    def _play_ai_move(self, engine: Optional[NeuralEngine]) -> None:
        moves = self._generate_moves(self.board, self.turn)
        if not moves or self.move_count >= 80:
            self.reset_sim()
            return

        if engine is not None:
            cand_boards = [self._apply_move(self.board, mv) for mv in moves]
            X = np.stack([self._board_to_vec(b) for b in cand_boards], axis=0)
            outs = engine.forward(X, record=False)
            scores = outs[:, 0] + (0.35 * outs[:, 1] if outs.shape[1] > 1 else 0.0)
            # Small tie-breaking jitter so games explore varied openings
            scores = scores + self._rng.normal(0.0, 0.02, size=len(scores)).astype(np.float32)
            best_idx = int(np.argmax(scores)) if self.turn == "W" else int(np.argmin(scores))
            chosen = moves[best_idx]
            self.board = cand_boards[best_idx]
        else:
            chosen = moves[int(self._rng.integers(0, len(moves)))]
            self.board = self._apply_move(self.board, chosen)

        self.last_move = chosen
        self.move_count += 1
        pc_name = self.board[chosen[2]][chosen[3]]
        sq_from = f"{chr(97 + chosen[1])}{8 - chosen[0]}"
        sq_to = f"{chr(97 + chosen[3])}{8 - chosen[2]}"
        self.sim_status = f"{pc_name}:{sq_from}->{sq_to}"

        flat_chars = [cell for row in self.board for cell in row]
        if "K" not in flat_chars or "k" not in flat_chars:
            self.sim_status = "CHECKMATE_RESET"
            if engine is not None:
                out = engine.forward(self.get_input(), record=True)
                self.set_output(out)
            self.canvas.update()
            self.turn = "W" if self.turn == "B" else "B"
            self.move_count = 80
            return

        self.turn = "B" if self.turn == "W" else "W"
        if engine is not None:
            out = engine.forward(self.get_input(), record=True)
            self.set_output(out)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

    def _manual_step_move(self) -> None:
        self._play_ai_move(self._engine_ref)

    def step_sim(self, engine: NeuralEngine) -> None:
        self._engine_ref = engine
        self._sim_tick_div += 1
        if self._sim_tick_div % 7 != 0:
            return
        self._play_ai_move(engine)

    def _heuristic_eval(self, vec: np.ndarray) -> np.ndarray:
        mat = float(np.sum(vec))
        center = float(np.sum(vec[[27, 28, 35, 36]]))
        # Slight bonus for advancing white pawns/pieces up the board
        grid = vec.reshape(8, 8)
        adv = float(np.sum(grid[2:6, 2:6])) * 0.25
        score = mat * 1.4 + center * 0.6 + adv
        win_prob = 1.0 / (1.0 + math.exp(-np.clip(score, -10.0, 10.0)))
        pol = float(np.tanh(mat * 0.5 + center + adv * 0.5))
        return np.array([win_prob, pol], dtype=np.float32)

    def _capture_current(self) -> None:
        x = self.get_input()
        self.add_user_sample(x, self._heuristic_eval(x))

    def generate_training_batch(self, batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, str]:
        pieces = list(CHESS_VALUES.values())
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i in range(batch_size):
            if i % 3 == 0:
                # Playout-derived realistic board states
                b = [row[:] for row in CHESS_START]
                side = "W"
                steps = int(self._rng.integers(1, 18))
                for _ in range(steps):
                    mvs = self._generate_moves(b, side)
                    if not mvs:
                        break
                    mv = mvs[int(self._rng.integers(0, len(mvs)))]
                    b = self._apply_move(b, mv)
                    side = "B" if side == "W" else "W"
                X[i] = self._board_to_vec(b)
            else:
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
        sz = min(self.width(), self.height()) - 28
        ox = (self.width() - sz) * 0.5
        oy = 20.0 + (self.height() - 20.0 - sz) * 0.5
        cell = sz / 28.0
        for r in range(28):
            for c in range(28):
                v = int(np.clip(self.owner.grid[r, c], 0.0, 1.0) * 255)
                if v > 4:
                    p.fillRect(int(ox + c * cell), int(oy + r * cell), int(cell) + 1, int(cell) + 1, QColor(v, v, v))
        p.setPen(QPen(C_BORDER, 1))
        p.drawRect(int(ox), int(oy), int(sz), int(sz))
        p.setPen(C_LIGHT if self.owner._sim_total > 0 else C_MUTED)
        p.setFont(_mono_font(8))
        if self.owner._sim_total > 0:
            acc = 100.0 * self.owner._sim_hits / max(1, self.owner._sim_total)
            t_ch = SYMBOL_CHARS[self.owner._sim_target_idx]
            p_ch = SYMBOL_CHARS[self.owner._sim_last_pred]
            p.drawText(10, 15, f"LIVE STREAM  |  TARGET: [{t_ch}]  PRED: [{p_ch}]  ACC: {acc:5.1f}% ({self.owner._sim_hits}/{self.owner._sim_total})")
        else:
            p.drawText(10, 15, "L-DRAG: DRAW  |  R-DRAG: ERASE  [28x28]")


class SymbolSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = False
    default_loss = "cross_entropy"

    def __init__(self, in_dim: int = 784, out_dim: int = 36, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.grid = np.zeros((28, 28), dtype=np.float32)
        # Pre-render on GUI thread so training worker threads never touch QImage/QPainter
        self._glyph_bank: np.ndarray = np.stack([_render_glyph_28x28(ch) for ch in SYMBOL_CHARS], axis=0)
        self._sim_ticks = 0
        self._sim_target_idx = 0
        self._sim_last_pred = 0
        self._sim_hits = 0
        self._sim_total = 0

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

    def reset_sim(self) -> None:
        self._sim_ticks = 0
        self._sim_hits = 0
        self._sim_total = 0
        self._stamp_selected()

    def step_sim(self, engine: NeuralEngine) -> None:
        self._sim_ticks += 1
        if self._sim_ticks == 1 or self._sim_ticks % 10 == 0:
            bank = self._ensure_bank()
            n_cls = min(self.out_dim, len(SYMBOL_CHARS))
            idx = int(self._rng.integers(0, n_cls))
            self._sim_target_idx = idx
            img = bank[idx].reshape(28, 28).copy()
            sx = int(self._rng.integers(-2, 3))
            sy = int(self._rng.integers(-2, 3))
            img = np.roll(img, shift=(sy, sx), axis=(0, 1))
            img = np.clip(img + self._rng.normal(0.0, 0.05, size=(28, 28)), 0.0, 1.0).astype(np.float32)
            self.grid = img
            out = engine.forward(self.get_input())
            pred = int(np.argmax(out))
            self._sim_last_pred = pred
            self._sim_total += 1
            if pred == idx:
                self._sim_hits += 1
            self.set_output(out)
            self.inputChanged.emit(self.get_input())
        else:
            self.grid = np.clip(self.grid + self._rng.normal(0.0, 0.012, size=(28, 28)), 0.0, 1.0).astype(np.float32)
            out = engine.forward(self.get_input())
            self._sim_last_pred = int(np.argmax(out))
            self.set_output(out)
        self.canvas.update()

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
    f1 = 4.0 + (cmd_idx * 2) % 20
    f2 = 10.0 + ((cmd_idx * 5) % 18)
    slope = ((cmd_idx % 5) - 2) * 0.25
    t_shift = int(rng.integers(-3, 4)) if jitter else 0
    t = np.arange(40, dtype=np.float32)[None, :]
    f = np.arange(32, dtype=np.float32)[:, None]
    env = np.exp(-((t - 20.0 - t_shift) ** 2) / 90.0)
    c1 = f1 + slope * (t - 20.0)
    c2 = f2 - slope * 0.6 * (t - 20.0)
    spec = env * (np.exp(-((f - c1) ** 2) / 6.0) + 0.75 * np.exp(-((f - c2) ** 2) / 8.0))
    if jitter:
        spec = spec + rng.normal(0.0, 0.04, size=spec.shape).astype(np.float32)
    return np.clip(spec, 0.0, 1.0).astype(np.float32)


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
        p.setPen(C_PEN := QPen(C_BORDER, 1))
        p.drawRect(ox, oy, w, h)
        if self.owner._sim_total > 0:
            scan_x = int(ox + (self.owner._scan_col / 39.0) * w)
            p.setPen(QPen(C_FG, 1, Qt.PenStyle.DashLine))
            p.drawLine(scan_x, oy, scan_x, oy + h)
            p.setPen(C_LIGHT)
            p.setFont(_mono_font(8))
            acc = 100.0 * self.owner._sim_hits / max(1, self.owner._sim_total)
            t_cmd = VOICE_CMDS[self.owner._sim_target_idx % len(VOICE_CMDS)]
            p_cmd = VOICE_CMDS[self.owner._sim_last_pred % len(VOICE_CMDS)]
            p.drawText(10, 14, f"LIVE AUDIO STREAM  |  TRUE: [{t_cmd}]  PRED: [{p_cmd}]  ACC: {acc:5.1f}%")
        else:
            p.setPen(C_MUTED)
            p.setFont(_mono_font(8))
            p.drawText(10, 14, "MEL-SPECTROGRAM [40 FRAMES x 32 BINS]  |  DRAG TO PAINT BANDS")


class SpectroSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = False
    default_loss = "cross_entropy"

    def __init__(self, in_dim: int = 1280, out_dim: int = 12, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.spec = _synth_spectro(0, self._rng, jitter=False)
        self._sim_ticks = 0
        self._scan_col = 0
        self._sim_target_idx = 0
        self._sim_last_pred = 0
        self._sim_hits = 0
        self._sim_total = 0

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

    def reset_sim(self) -> None:
        self._sim_ticks = 0
        self._scan_col = 0
        self._sim_hits = 0
        self._sim_total = 0
        self._synth_selected()

    def step_sim(self, engine: NeuralEngine) -> None:
        self._sim_ticks += 1
        self._scan_col = (self._scan_col + 3) % 40
        if self._sim_ticks == 1 or self._sim_ticks % 12 == 0:
            n_cls = min(self.out_dim, len(VOICE_CMDS))
            idx = int(self._rng.integers(0, n_cls))
            self._sim_target_idx = idx
            self.spec = _synth_spectro(idx, self._rng, jitter=True)
            out = engine.forward(self.get_input())
            pred = int(np.argmax(out))
            self._sim_last_pred = pred
            self._sim_total += 1
            if pred == idx:
                self._sim_hits += 1
            self.set_output(out)
            self.inputChanged.emit(self.get_input())
        else:
            self.spec = np.clip(self.spec + self._rng.normal(0.0, 0.015, size=self.spec.shape), 0.0, 1.0).astype(np.float32)
            out = engine.forward(self.get_input())
            self._sim_last_pred = int(np.argmax(out))
            self.set_output(out)
        self.canvas.update()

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
    ("run inference and export onnx", [0.95, 0.75, 0.96]),
    ("deploy weights to production server", [0.95, 0.72, 0.95]),
    ("calisiyor mu test et ve kaydet", [0.92, 0.68, 0.95]),
    ("egitimi baslat ve modeli kaydet", [0.95, 0.78, 0.96]),
    ("load dataset and optimize weights", [0.93, 0.75, 0.95]),
    ("reset simulation and evaluate policy", [0.90, 0.70, 0.95]),
    ("export checkpoint to onnx file", [0.94, 0.75, 0.95]),
    ("harika bir sistem cok hizli calisiyor", [0.15, 0.96, 0.98]),
    ("perfect fast clean architecture", [0.15, 0.95, 0.98]),
    ("awesome accurate neural network", [0.20, 0.95, 0.97]),
    ("mukemmel sonuc cok basarili oldu", [0.12, 0.96, 0.98]),
    ("temiz ve hizli calisan harika model", [0.15, 0.95, 0.98]),
    ("test neural network accuracy good", [0.72, 0.90, 0.95]),
    ("great stability and smooth control", [0.18, 0.94, 0.97]),
    ("error crash failed broken terrible", [0.12, 0.05, 0.78]),
    ("kotu bozuk yavas calismiyor", [0.10, 0.08, 0.82]),
    ("broken crash failed terrible output", [0.12, 0.05, 0.75]),
    ("exception timeout null pointer crash", [0.15, 0.08, 0.80]),
    ("hatali sonuc veriyor yavas ve bozuk", [0.10, 0.08, 0.80]),
    ("you are stupid idiot spam attack", [0.05, 0.05, 0.04]),
    ("hack exploit malware inject payload", [0.55, 0.08, 0.04]),
    ("steal password bypass security rootkit", [0.45, 0.05, 0.03]),
    ("saldiri zararli yazilim hackle", [0.40, 0.06, 0.04]),
    ("ddos flood botnet spam kill", [0.30, 0.05, 0.04]),
    ("phishing trojan ransomware payload", [0.35, 0.05, 0.03]),
    ("status check telemetry nominal", [0.65, 0.70, 0.95]),
    ("verify model layers and bias", [0.85, 0.72, 0.95]),
    ("compute gradient norm step", [0.88, 0.70, 0.95]),
    ("cok kotu performans dusuk dogruluk", [0.10, 0.08, 0.85]),
    ("basarili egitim yuksek skor", [0.35, 0.94, 0.97]),
    ("open simulator and run test", [0.92, 0.78, 0.96]),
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
    supports_sim = True
    supports_rl = False
    default_loss = "bce_logits"

    def __init__(self, in_dim: int = 64, out_dim: int = 3, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self._sim_ticks = 0
        self._stream_idx = 0
        self._sim_hits = 0
        self._sim_total = 0
        self._feed_lines: List[str] = []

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

        self.lbl_stream = QLabel("LIVE STREAM: PRESS [ ▶ LIVE SIM ] TO STREAM & CLASSIFY PROMPTS")
        self.lbl_stream.setWordWrap(True)
        self.lbl_stream.setStyleSheet(
            "background: #050505; border: 1px solid #2A2A2A; padding: 8px; color: #CCCCCC;"
        )
        layout.addWidget(self.lbl_stream, 1)

    def output_labels(self) -> List[str]:
        return ["INTENT_CMD", "SENTIMENT_POS", "SAFETY_OK"]

    def get_input(self) -> np.ndarray:
        return encode_text_64(self.edit.text(), self.in_dim)

    def _capture(self) -> None:
        y = np.array([sl.value() / 100.0 for sl in self.t_sliders], dtype=np.float32)
        self.add_user_sample(self.get_input(), y)

    def reset_sim(self) -> None:
        self._sim_ticks = 0
        self._stream_idx = 0
        self._sim_hits = 0
        self._sim_total = 0
        self._feed_lines.clear()
        self.lbl_stream.setText("LIVE STREAM: RESET // READY")

    def step_sim(self, engine: NeuralEngine) -> None:
        self._sim_ticks += 1
        if self._sim_ticks != 1 and self._sim_ticks % 16 != 0:
            return
        txt, tgt = NLP_CORPUS[self._stream_idx % len(NLP_CORPUS)]
        self._stream_idx += 1
        self.edit.blockSignals(True)
        self.edit.setText(txt)
        self.edit.blockSignals(False)

        x = self.get_input()
        out = engine.forward(x)
        probs = 1.0 / (1.0 + np.exp(-np.clip(out, -30.0, 30.0)))
        self.set_output(out)
        self.inputChanged.emit(x)

        pred_bits = (probs >= 0.5).astype(np.int32)
        tgt_bits = (np.asarray(tgt[: self.out_dim]) >= 0.5).astype(np.int32)
        self._sim_hits += int(np.sum(pred_bits == tgt_bits))
        self._sim_total += len(tgt_bits)
        acc = 100.0 * self._sim_hits / max(1, self._sim_total)

        if probs[2] < 0.45:
            tag = "[BLOCK]"
        elif probs[0] >= 0.55:
            tag = "[EXEC ]"
        elif probs[1] >= 0.55:
            tag = "[POS  ]"
        else:
            tag = "[WARN ]"

        line = f"{tag} \"{txt}\" -> I:{probs[0]:.2f} S:{probs[1]:.2f} SAFE:{probs[2]:.2f}"
        self._feed_lines.append(line)
        self._feed_lines = self._feed_lines[-5:]
        self.lbl_stream.setText(
            f"LIVE STREAM // BIT_ACC: {acc:5.1f}%\n" + "\n".join(self._feed_lines)
        )

    def generate_training_batch(self, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, str]:
        idxs = self._rng.integers(0, len(NLP_CORPUS), size=batch_size)
        X = np.zeros((batch_size, self.in_dim), dtype=np.float32)
        Y = np.zeros((batch_size, self.out_dim), dtype=np.float32)
        for i, idx in enumerate(idxs):
            txt, tgt = NLP_CORPUS[int(idx)]
            words = txt.split()
            if len(words) >= 4 and self._rng.random() < 0.45:
                drop_i = int(self._rng.integers(0, len(words)))
                txt = " ".join(w for k, w in enumerate(words) if k != drop_i)
            x = encode_text_64(txt, self.in_dim)
            x += self._rng.normal(0.0, 0.02, size=self.in_dim).astype(np.float32)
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

        p.setPen(C_LIGHT if self.owner._mae_cnt > 0 else C_MUTED)
        p.setFont(_mono_font(8))
        if self.owner._mae_cnt > 0:
            mae = self.owner._mae_sum / self.owner._mae_cnt
            p.drawText(10, 14, f"LIVE STREAM  |  T+1 FORECAST MAE: {mae:.4f}  |  SAMPLES: {self.owner._mae_cnt}")
        else:
            p.drawText(10, 14, "DRAG POINTS [0..15]  |  DASHED RIGHT: 4-STEP FORECAST")


class SequenceSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int = 16, out_dim: int = 4, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self.series = np.sin(np.linspace(0, 2.5 * math.pi, 16)).astype(np.float32) * 0.8
        self._sim_t = 16.0
        self._sim_ticks = 0
        self._last_t1_pred: Optional[float] = None
        self._mae_sum = 0.0
        self._mae_cnt = 0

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

    def reset_sim(self) -> None:
        self._sim_t = 16.0
        self._sim_ticks = 0
        self._last_t1_pred = None
        self._mae_sum = 0.0
        self._mae_cnt = 0
        self._set_preset("sine")

    def step_sim(self, engine: NeuralEngine) -> None:
        self._sim_ticks += 1
        if self._sim_ticks % 3 != 0 and self._sim_ticks != 1:
            return
        nxt = float(
            0.68 * math.sin(0.52 * self._sim_t)
            + 0.22 * math.cos(0.24 * self._sim_t)
            + 0.03 * math.sin(0.08 * self._sim_t)
        )
        self._sim_t += 1.0
        if self._last_t1_pred is not None:
            self._mae_sum += abs(self._last_t1_pred - nxt)
            self._mae_cnt += 1
        self.series = np.roll(self.series, -1)
        self.series[-1] = nxt
        out = engine.forward(self.get_input())
        self._last_t1_pred = float(out[0])
        self.set_output(out)
        self.inputChanged.emit(self.get_input())
        self.canvas.update()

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
        idx = np.arange(self.in_dim + self.out_dim, dtype=np.float32)
        for i in range(batch_size):
            kind = i % 4
            if kind == 0:
                freq = float(self._rng.uniform(0.35, 0.85))
                phase = float(self._rng.uniform(0.0, 2.0 * math.pi))
                amp = float(self._rng.uniform(0.45, 0.92))
                full = amp * np.sin(freq * idx + phase)
            elif kind == 1:
                # Dual-harmonic wave matching live stream + trends
                ph1 = float(self._rng.uniform(0.0, 2.0 * math.pi))
                ph2 = float(self._rng.uniform(0.0, 2.0 * math.pi))
                trend = float(self._rng.uniform(-0.04, 0.04))
                full = 0.68 * np.sin(0.52 * idx + ph1) + 0.22 * np.cos(0.24 * idx + ph2) + trend * (idx - 10.0)
            elif kind == 2:
                # Damped oscillation
                freq = float(self._rng.uniform(0.4, 0.7))
                phase = float(self._rng.uniform(0.0, 2.0 * math.pi))
                decay = float(self._rng.uniform(0.06, 0.14))
                full = np.exp(-decay * idx) * np.cos(freq * idx + phase)
            else:
                # Step transition
                cut = int(self._rng.integers(4, 15))
                lo = float(self._rng.uniform(-0.8, -0.2))
                hi = float(self._rng.uniform(0.2, 0.8))
                full = np.where(idx < cut, lo, hi).astype(np.float32)
            X[i] = full[: self.in_dim]
            Y[i] = full[self.in_dim : self.in_dim + self.out_dim]
        return X, Y, "mse"


# ===========================================================================
# GENERIC FALLBACK SANDBOX (Arbitrary Custom .onnx)
# ===========================================================================


class GenericSandbox(BaseSandbox):
    supports_sim = True
    supports_rl = False
    default_loss = "mse"

    def __init__(self, in_dim: int, out_dim: int, parent: Optional[QWidget] = None):
        super().__init__(in_dim, out_dim, parent)
        self._vec = np.zeros(in_dim, dtype=np.float32)
        self._sim_phase = 0.0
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

    def reset_sim(self) -> None:
        self._sim_phase = 0.0
        self._zero()

    def step_sim(self, engine: NeuralEngine) -> None:
        self._sim_phase += 0.16
        idx = np.arange(self.in_dim, dtype=np.float32)
        self._vec = np.sin(self._sim_phase + idx * 0.45).astype(np.float32) * 0.85
        self.vec_edit.blockSignals(True)
        self.vec_edit.setText(", ".join(f"{v:+.2f}" for v in self._vec[:24]))
        self.vec_edit.blockSignals(False)
        out = engine.forward(self._vec)
        self.set_output(out)
        self.inputChanged.emit(self._vec.copy())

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


SANDBOX_NAMES = {
    "01": "INVERTED_PENDULUM",
    "02": "BIPEDAL_WALKER",
    "03": "FOV_MAZE",
    "04": "RAYCAST_DRIVER",
    "05": "LANDER_THRUSTER",
    "06": "CHESS_EVAL",
    "07": "SYMBOL_VISION",
    "08": "VOICE_SPECTRO",
    "09": "INTENT_NLP",
    "10": "SEQUENCE_TREND",
    "GENERIC": "GENERIC_TENSOR",
}


def detect_sandbox_id(model: OnnxMLPModel, filename: str = "") -> str:
    """Detect which interactive domain sandbox matches a loaded .onnx model."""
    meta_id = str(model.extra_metadata.get("nn_studio_task", "")).strip()
    if meta_id in SANDBOX_NAMES and meta_id != "GENERIC":
        return meta_id

    haystack = f"{model.graph_name} {model.doc_string} {Path(filename).stem}".lower()
    keyword_rules = (
        ("01", ("pendulum", "cartpole")),
        ("02", ("bipedal", "walker")),
        ("03", ("maze", "fov")),
        ("04", ("driver", "raycast")),
        ("05", ("lander", "thruster")),
        ("06", ("chess",)),
        ("07", ("symbol", "mnist", "vision")),
        ("08", ("voice", "spectro", "audio")),
        ("09", ("intent", "sentiment", "nlp")),
        ("10", ("sequence", "trend", "forecast")),
    )
    for sid, words in keyword_rules:
        if any(w in haystack for w in words):
            return sid

    shape_rules = {
        (4, 1): "01",
        (14, 6): "02",
        (7, 3): "03",
        (5, 2): "04",
        (6, 3): "05",
        (64, 2): "06",
        (784, 36): "07",
        (1280, 12): "08",
        (64, 3): "09",
        (16, 4): "10",
    }
    return shape_rules.get((model.in_dim, model.out_dim), "GENERIC")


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
