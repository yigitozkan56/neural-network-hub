"""NN.STUDIO // Compact Neural Network Workbench (Test, Use & Continue Training)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Ensure package imports work when executed directly (`python studio/nn_studio.py`) or via PyInstaller
if __package__ in (None, ""):
    _HERE = Path(__file__).resolve().parent
    _PARENT = _HERE.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

from studio.nn_engine import NeuralEngine, load_dataset_file
from studio.onnx_codec import (
    OnnxMLPModel,
    export_weights_json,
    import_weights_json,
    load_onnx_mlp,
    save_onnx_mlp,
)


def get_bundle_root() -> Path:
    """Return directory containing bundled read-only assets (models/, models.json)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_user_data_root() -> Path:
    """Return writable base directory next to executable or repo root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def load_manifest(bundle_root: Path) -> List[dict]:
    manifest_path = bundle_root / "models.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(data.get("models", []))
    return []


def run_self_test() -> int:
    """Verify ONNX load, sandbox detection, forward pass, backprop, and lossless .onnx round-trip."""
    from studio.sandboxes import detect_sandbox_id

    root = get_bundle_root()
    models_dir = root / "models"
    trained_dir = models_dir / "trained"
    onnx_files = sorted(models_dir.glob("*.onnx"))
    if trained_dir.exists():
        onnx_files.extend(sorted(trained_dir.glob("*.onnx")))
    if not onnx_files:
        print("SELF-TEST FAIL: No .onnx files found in", models_dir)
        return 1

    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for p in onnx_files:
            model = load_onnx_mlp(p)
            sid = detect_sandbox_id(model, p.name)
            engine = NeuralEngine(model)
            x = rng.normal(0.0, 0.5, size=(8, model.in_dim)).astype(np.float32)
            y_before = engine.forward(x)
            assert y_before.shape == (8, model.out_dim), f"Bad output shape for {p.name}"
            assert np.all(np.isfinite(y_before)), f"Non-finite forward output for {p.name}"

            # Run 3 supervised steps
            y_tgt = rng.uniform(-0.5, 0.5, size=(8, model.out_dim)).astype(np.float32)
            losses = []
            for _ in range(3):
                loss, _, gnorm = engine.train_step_supervised(x, y_tgt, loss_type="mse", lr=0.005)
                assert np.isfinite(loss) and np.isfinite(gnorm), f"Non-finite training for {p.name}"
                losses.append(loss)

            # Save modified ONNX and reload
            out_onnx = tmp_path / p.name
            save_onnx_mlp(engine.model, out_onnx)
            reloaded = load_onnx_mlp(out_onnx)
            assert detect_sandbox_id(reloaded, out_onnx.name) == sid, f"Sandbox mismatch for {p.name}"
            eng2 = NeuralEngine(reloaded)
            y_after = eng2.forward(x)
            y_expected = engine.forward(x)
            assert np.allclose(y_after, y_expected, atol=1e-5), f"Round-trip mismatch for {p.name}"
            print(
                f"[OK] {p.name:36s} | SB={sid:7s} | IN={model.in_dim:4d} OUT={model.out_dim:2d} "
                f"PARAMS={model.total_params:6d} | LOSS {losses[0]:.4f}->{losses[-1]:.4f}"
            )

    print(f"SELF-TEST PASSED: {len(onnx_files)} models verified.")
    return 0


# ---------------------------------------------------------------------------
# GUI Application (imported lazily so --self-test runs headless with zero GUI)
# ---------------------------------------------------------------------------


def launch_gui(initial_onnx: Optional[str] = None) -> int:
    from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QStackedWidget,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    from studio.sandboxes import SANDBOX_NAMES, BaseSandbox, create_sandbox, detect_sandbox_id
    from studio.theme import BRUTALIST_QSS
    from studio.widgets import (
        NeuralGraphWidget,
        OutputBarsWidget,
        SparklineWidget,
        WeightHistWidget,
    )

    class TrainingWorker(QThread):
        stepDone = pyqtSignal(int, float, float, float, float)
        finishedRun = pyqtSignal(str)
        failedRun = pyqtSignal(str)

        def __init__(
            self,
            engine: NeuralEngine,
            sandbox: BaseSandbox,
            mode: str,
            optimizer: str,
            loss_type: str,
            lr: float,
            batch_size: int,
            total_steps: int,
            custom_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            speed_mult: int = 1,
            headless: bool = False,
        ):
            super().__init__()
            self.engine = engine
            self.sandbox = sandbox
            self.mode = mode
            self.optimizer = optimizer
            self.loss_type = loss_type
            self.lr = lr
            self.batch_size = batch_size
            self.total_steps = total_steps
            self.custom_data = custom_data
            self.speed_mult = max(1, int(speed_mult))
            self.headless = bool(headless)
            self._paused = False
            self._stop = False

        def set_paused(self, paused: bool) -> None:
            self._paused = paused

        def request_stop(self) -> None:
            self._stop = True

        def _exec_single_step(self, rng: np.random.Generator, record: bool) -> Tuple[float, float, float]:
            if self.mode == "ES_RL":
                pop = 8 if self.speed_mult >= 20 else 10
                return self.engine.train_step_es(
                    self.sandbox.evaluate_rl_episode,
                    sigma=0.04,
                    lr=max(0.002, self.lr * 3.0),
                    pop_size=pop,
                )
            if self.mode == "CAPTURED":
                ds = self.sandbox.get_user_dataset()
                if ds is None:
                    raise ValueError("No captured samples yet. Use [+ TRAIN SAMPLE] in Sandbox first.")
                X_all, Y_all, ds_loss = ds
                idx = rng.integers(0, len(X_all), size=min(self.batch_size, len(X_all)))
                return self.engine.train_step_supervised(
                    X_all[idx],
                    Y_all[idx],
                    loss_type=self.loss_type or ds_loss,
                    lr=self.lr,
                    optimizer=self.optimizer,
                    record=record,
                )
            if self.mode == "DATASET":
                if self.custom_data is None:
                    raise ValueError("No CSV/JSON dataset loaded.")
                X_all, Y_all = self.custom_data
                idx = rng.integers(0, len(X_all), size=min(self.batch_size, len(X_all)))
                return self.engine.train_step_supervised(
                    X_all[idx],
                    Y_all[idx],
                    loss_type=self.loss_type,
                    lr=self.lr,
                    optimizer=self.optimizer,
                    record=record,
                )

            X_b, Y_b, auto_loss = self.sandbox.generate_training_batch(self.batch_size)
            chosen_loss = auto_loss if self.loss_type == "AUTO" else self.loss_type
            return self.engine.train_step_supervised(
                X_b,
                Y_b,
                loss_type=chosen_loss,
                lr=self.lr,
                optimizer=self.optimizer,
                record=record,
            )

        def run(self) -> None:
            try:
                self.engine.push_snapshot()
                rng = np.random.default_rng()
                t0 = time.perf_counter()
                step = 0
                chunk = self.speed_mult
                while step < self.total_steps:
                    while self._paused and not self._stop:
                        time.sleep(0.05)
                    if self._stop:
                        self.finishedRun.emit(f"STOPPED AT STEP {step}")
                        return

                    batch_n = min(chunk, self.total_steps - step)
                    last_loss = 0.0
                    last_metric = 0.0
                    last_gnorm = 0.0
                    for k in range(batch_n):
                        if self._stop:
                            self.finishedRun.emit(f"STOPPED AT STEP {step}")
                            return
                        is_chunk_end = k == batch_n - 1
                        rec = is_chunk_end and not self.headless
                        last_loss, last_metric, last_gnorm = self._exec_single_step(rng, record=rec)
                        step += 1

                    elapsed = max(1e-4, time.perf_counter() - t0)
                    sps = step / elapsed
                    self.stepDone.emit(step, last_loss, last_metric, last_gnorm, sps)
                    if self.speed_mult == 1:
                        time.sleep(0.004)

                elapsed = max(1e-4, time.perf_counter() - t0)
                self.finishedRun.emit(
                    f"COMPLETED {self.total_steps} STEPS IN {elapsed:.2f}S ({self.total_steps / elapsed:.0f} STEPS/S)"
                )
            except Exception as exc:
                self.failedRun.emit(str(exc))

    class MainWindow(QMainWindow):
        def __init__(self, initial_onnx: Optional[str] = None):
            super().__init__()
            self.bundle_root = get_bundle_root()
            self.user_root = get_user_data_root()
            self.manifest = load_manifest(self.bundle_root)

            self.engines: Dict[str, NeuralEngine] = {}
            self.model_entries: List[dict] = []
            self.active_key: str = ""
            self.active_sandbox: Optional[BaseSandbox] = None
            self.custom_dataset: Optional[Tuple[np.ndarray, np.ndarray]] = None
            self.custom_dataset_name: str = ""
            self.worker: Optional[TrainingWorker] = None
            self._last_ui_refresh = 0.0

            self.setWindowTitle("NN.STUDIO // COMPACT NEURAL WORKBENCH")
            self.resize(1140, 690)
            self.setMinimumSize(960, 600)
            self.setAcceptDrops(True)

            self.sim_timer = QTimer(self)
            self.sim_timer.setInterval(45)
            self.sim_timer.timeout.connect(self._on_sim_tick)

            self._discover_models()
            self._build_ui()
            if initial_onnx and Path(initial_onnx).exists():
                self._load_external_onnx(initial_onnx, auto_sim=True)
            elif self.model_entries:
                self._select_model(self.model_entries[0]["key"])

        def _discover_models(self) -> None:
            models_dir = self.bundle_root / "models"
            trained_dir = models_dir / "trained"
            if self.manifest:
                for m in self.manifest:
                    if m.get("trained"):
                        continue
                    base_p = models_dir / m["filename"]
                    trained_p = trained_dir / f"{Path(m['filename']).stem}_trained.onnx"
                    chosen = trained_p if trained_p.exists() else base_p
                    if chosen.exists():
                        sub = f"PRE-TRAINED // {m['category']}" if trained_p.exists() else m["category"]
                        self.model_entries.append(
                            {
                                "key": m["id"],
                                "id": m["id"],
                                "sandbox_id": m["id"],
                                "name": m["name"],
                                "category": sub,
                                "architecture": m["architecture"],
                                "path": str(chosen),
                            }
                        )
            else:
                for idx, p in enumerate(sorted(models_dir.glob("*.onnx")), start=1):
                    trained_p = trained_dir / f"{p.stem}_trained.onnx"
                    chosen = trained_p if trained_p.exists() else p
                    sid = f"{idx:02d}"
                    self.model_entries.append(
                        {
                            "key": sid,
                            "id": sid,
                            "sandbox_id": sid,
                            "name": p.stem.upper(),
                            "category": "PRE-TRAINED" if trained_p.exists() else "LOCAL",
                            "architecture": "ONNX MLP",
                            "path": str(chosen),
                        }
                    )

        def _build_ui(self) -> None:
            central = QWidget()
            self.setCentralWidget(central)
            root_lay = QVBoxLayout(central)
            root_lay.setContentsMargins(0, 0, 0, 0)
            root_lay.setSpacing(0)

            # 1. Top Telemetry Bar (38px)
            topbar = QFrame()
            topbar.setObjectName("TopBar")
            topbar.setFixedHeight(38)
            tlay = QHBoxLayout(topbar)
            tlay.setContentsMargins(10, 4, 10, 4)
            tlay.setSpacing(8)

            brand = QLabel("■ NN.STUDIO // VER.1.0")
            brand.setObjectName("HeaderTitle")
            tlay.addWidget(brand)

            self.lbl_active_model = QLabel("[NO MODEL]")
            self.lbl_active_model.setObjectName("MutedTag")
            tlay.addWidget(self.lbl_active_model, 1)

            btn_open = QPushButton("[ LOAD .ONNX ]")
            btn_save = QPushButton("[ SAVE .ONNX ]")
            btn_save_as = QPushButton("[ SAVE AS ]")
            btn_open.clicked.connect(self._open_custom_onnx)
            btn_save.clicked.connect(self._save_current_onnx)
            btn_save_as.clicked.connect(self._save_as_onnx)
            tlay.addWidget(btn_open)
            tlay.addWidget(btn_save)
            tlay.addWidget(btn_save_as)
            root_lay.addWidget(topbar)

            # 2. Main Split Area (Left Rail + Center Stage)
            body = QHBoxLayout()
            body.setContentsMargins(0, 0, 0, 0)
            body.setSpacing(0)

            # Left Model Rail (220px)
            rail = QFrame()
            rail.setObjectName("LeftRail")
            rail.setFixedWidth(220)
            rlay = QVBoxLayout(rail)
            rlay.setContentsMargins(0, 0, 0, 0)
            rlay.setSpacing(0)

            rail_hdr = QLabel("  [00] MODEL_DECK")
            rail_hdr.setObjectName("MutedTag")
            rail_hdr.setFixedHeight(28)
            rail_hdr.setStyleSheet("border-bottom: 1px solid #2A2A2A; padding-left: 8px;")
            rlay.addWidget(rail_hdr)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.rail_container = QWidget()
            self.rail_list_lay = QVBoxLayout(self.rail_container)
            self.rail_list_lay.setContentsMargins(0, 0, 0, 0)
            self.rail_list_lay.setSpacing(0)
            self.rail_buttons: Dict[str, QPushButton] = {}
            for entry in self.model_entries:
                self._add_rail_button(entry)
            self.rail_list_lay.addStretch(1)
            scroll.setWidget(self.rail_container)
            rlay.addWidget(scroll, 1)

            btn_add_custom = QPushButton("[ + IMPORT .ONNX ]")
            btn_add_custom.clicked.connect(self._open_custom_onnx)
            rlay.addWidget(btn_add_custom)
            body.addWidget(rail)

            # Center Stage
            center = QWidget()
            clay = QVBoxLayout(center)
            clay.setContentsMargins(0, 0, 0, 0)
            clay.setSpacing(0)

            # Tab Bar
            tab_bar = QHBoxLayout()
            tab_bar.setContentsMargins(0, 0, 0, 0)
            tab_bar.setSpacing(0)
            self.tab_buttons: List[QPushButton] = []
            for idx, title in enumerate(
                ("[01] TEST & SANDBOX", "[02] CONTINUE TRAINING", "[03] TENSOR I/O & WEIGHTS")
            ):
                tb = QPushButton(title)
                tb.setObjectName("TabBtn")
                tb.setCheckable(True)
                tb.clicked.connect(lambda _=False, i=idx: self._switch_tab(i))
                tab_bar.addWidget(tb)
                self.tab_buttons.append(tb)
            spacer = QFrame()
            spacer.setStyleSheet("background: #0A0A0A; border-bottom: 1px solid #2A2A2A;")
            tab_bar.addWidget(spacer, 1)
            clay.addLayout(tab_bar)

            self.stack = QStackedWidget()
            clay.addWidget(self.stack, 1)

            self._build_tab_sandbox()
            self._build_tab_training()
            self._build_tab_inspector()
            self._switch_tab(0)

            body.addWidget(center, 1)
            root_lay.addLayout(body, 1)

            # 3. Bottom Telemetry Strip (24px)
            bot = QFrame()
            bot.setObjectName("BottomBar")
            bot.setFixedHeight(24)
            blay = QHBoxLayout(bot)
            blay.setContentsMargins(10, 0, 10, 0)
            blay.setSpacing(16)
            self.lbl_params = QLabel("PARAMS: 0")
            self.lbl_steps = QLabel("TRAIN_STEPS: 0")
            self.lbl_status = QLabel("READY")
            self.lbl_runtime = QLabel("ENGINE: NUMPY_FP32 // ZERO-DEP")
            self.lbl_runtime.setObjectName("MutedTag")
            blay.addWidget(self.lbl_params)
            blay.addWidget(self.lbl_steps)
            blay.addWidget(self.lbl_status, 1)
            blay.addWidget(self.lbl_runtime)
            root_lay.addWidget(bot)

        def _add_rail_button(self, entry: dict) -> None:
            btn = QPushButton(f"[{entry['id']}] {entry['name']}\n     {entry['category']}")
            btn.setObjectName("ModelRailItem")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, k=entry["key"]: self._select_model(k))
            self.rail_list_lay.insertWidget(max(0, self.rail_list_lay.count() - 1), btn)
            self.rail_buttons[entry["key"]] = btn

        def _build_tab_sandbox(self) -> None:
            page = QWidget()
            lay = QHBoxLayout(page)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.setSpacing(10)

            # Left: Sandbox host + sim bar
            left_box = QFrame()
            left_box.setObjectName("PanelBox")
            llay = QVBoxLayout(left_box)
            llay.setContentsMargins(10, 10, 10, 10)
            llay.setSpacing(8)

            hdr = QHBoxLayout()
            self.lbl_sandbox_title = QLabel("[01] INTERACTIVE SANDBOX")
            self.lbl_sandbox_title.setObjectName("SectionTag")
            hdr.addWidget(self.lbl_sandbox_title, 1)
            self.btn_run_once = QPushButton("[ RUN INFERENCE ]")
            self.btn_live_sim = QPushButton("[ ▶ LIVE SIM ]")
            self.btn_live_sim.setCheckable(True)
            self.btn_run_once.clicked.connect(self._run_inference)
            self.btn_live_sim.toggled.connect(self._toggle_live_sim)
            hdr.addWidget(self.btn_run_once)
            hdr.addWidget(self.btn_live_sim)
            llay.addLayout(hdr)

            self.sandbox_host = QVBoxLayout()
            self.sandbox_host.setContentsMargins(0, 0, 0, 0)
            llay.addLayout(self.sandbox_host, 1)
            lay.addWidget(left_box, 3)

            # Right: Live topology & outputs
            right_box = QFrame()
            right_box.setObjectName("PanelBox")
            rlay = QVBoxLayout(right_box)
            rlay.setContentsMargins(10, 10, 10, 10)
            rlay.setSpacing(8)

            self.graph_widget = NeuralGraphWidget()
            self.output_bars = OutputBarsWidget()
            self.lbl_tensor_preview = QLabel("IN_TENSOR: []")
            self.lbl_tensor_preview.setObjectName("MutedTag")
            self.lbl_tensor_preview.setWordWrap(True)

            rlay.addWidget(self.graph_widget, 1)
            rlay.addWidget(self.output_bars, 1)
            rlay.addWidget(self.lbl_tensor_preview)
            lay.addWidget(right_box, 2)

            self.stack.addWidget(page)

        def _build_tab_training(self) -> None:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.setSpacing(10)

            ctrl_box = QFrame()
            ctrl_box.setObjectName("PanelBox")
            clay = QVBoxLayout(ctrl_box)
            clay.setContentsMargins(10, 10, 10, 10)
            clay.setSpacing(8)

            row1 = QHBoxLayout()
            row1.setSpacing(8)
            row1.addWidget(QLabel("MODE"))
            self.cb_train_mode = QComboBox()
            self.cb_train_mode.addItem("BUILT-IN TASK", "BUILTIN_TASK")
            self.cb_train_mode.addItem("CAPTURED SAMPLES (0)", "CAPTURED")
            self.cb_train_mode.addItem("EXTERNAL CSV/JSON", "DATASET")
            self.cb_train_mode.addItem("ES-RL EPISODE", "ES_RL")
            row1.addWidget(self.cb_train_mode, 1)

            row1.addWidget(QLabel("OPT"))
            self.cb_opt = QComboBox()
            self.cb_opt.addItems(["Adam", "SGD"])
            row1.addWidget(self.cb_opt)

            row1.addWidget(QLabel("LOSS"))
            self.cb_loss = QComboBox()
            self.cb_loss.addItems(["AUTO", "mse", "huber", "cross_entropy", "bce_logits"])
            row1.addWidget(self.cb_loss)

            row1.addWidget(QLabel("LR"))
            self.sp_lr = QDoubleSpinBox()
            self.sp_lr.setDecimals(4)
            self.sp_lr.setRange(0.0001, 0.2)
            self.sp_lr.setSingleStep(0.001)
            self.sp_lr.setValue(0.003)
            row1.addWidget(self.sp_lr)

            row1.addWidget(QLabel("BATCH"))
            self.sp_batch = QSpinBox()
            self.sp_batch.setRange(4, 512)
            self.sp_batch.setValue(48)
            row1.addWidget(self.sp_batch)

            row1.addWidget(QLabel("STEPS"))
            self.sp_steps = QSpinBox()
            self.sp_steps.setRange(10, 20000)
            self.sp_steps.setValue(300)
            row1.addWidget(self.sp_steps)

            row1.addWidget(QLabel("SPEED"))
            self.cb_speed = QComboBox()
            self.cb_speed.addItem("1x NORMAL", (1, False))
            self.cb_speed.addItem("5x FAST", (5, False))
            self.cb_speed.addItem("20x TURBO", (20, False))
            self.cb_speed.addItem("50x MAX (HEADLESS)", (50, True))
            self.cb_speed.setCurrentIndex(2)
            row1.addWidget(self.cb_speed)
            clay.addLayout(row1)

            row2 = QHBoxLayout()
            row2.setSpacing(6)
            self.btn_train_start = QPushButton("[ ▶ START TRAINING ]")
            self.btn_train_start.setObjectName("PrimaryBtn")
            self.btn_train_turbo = QPushButton("[ ⚡ TURBO TRAIN (+500) ]")
            self.btn_train_turbo.setObjectName("PrimaryBtn")
            self.btn_train_pause = QPushButton("[ ⏸ PAUSE ]")
            self.btn_train_pause.setCheckable(True)
            self.btn_train_pause.setEnabled(False)
            self.btn_train_stop = QPushButton("[ ■ STOP ]")
            self.btn_train_stop.setEnabled(False)
            self.btn_undo = QPushButton("[ ↺ UNDO ]")
            self.btn_revert = QPushButton("[ REVERT BASELINE ]")
            self.btn_reinit = QPushButton("[ RE-INIT XAVIER ]")
            self.btn_load_ds = QPushButton("[ LOAD CSV/JSON ]")

            self.btn_train_start.clicked.connect(self._start_training)
            self.btn_train_turbo.clicked.connect(self._start_turbo_training)
            self.btn_train_pause.toggled.connect(self._pause_training)
            self.btn_train_stop.clicked.connect(self._stop_training)
            self.btn_undo.clicked.connect(self._undo_weights)
            self.btn_revert.clicked.connect(self._revert_baseline)
            self.btn_reinit.clicked.connect(self._reinit_weights)
            self.btn_load_ds.clicked.connect(self._load_external_dataset)

            for b in (
                self.btn_train_start,
                self.btn_train_turbo,
                self.btn_train_pause,
                self.btn_train_stop,
                self.btn_undo,
                self.btn_revert,
                self.btn_reinit,
                self.btn_load_ds,
            ):
                row2.addWidget(b)
            clay.addLayout(row2)
            lay.addWidget(ctrl_box)

            self.sparkline = SparklineWidget()
            lay.addWidget(self.sparkline, 1)

            self.lbl_train_log = QLabel("TRAIN_LOG: READY TO CONTINUE TRAINING FROM LOADED CHECKPOINT")
            self.lbl_train_log.setObjectName("MutedTag")
            lay.addWidget(self.lbl_train_log)

            self.stack.addWidget(page)

        def _build_tab_inspector(self) -> None:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.setSpacing(10)

            self.table_layers = QTableWidget(0, 8)
            self.table_layers.setHorizontalHeaderLabels(
                ["LAYER", "SHAPE", "PARAMS", "ACT", "MIN", "MAX", "STD", "L2_NORM"]
            )
            self.table_layers.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            self.table_layers.verticalHeader().setVisible(False)
            self.table_layers.setAlternatingRowColors(True)
            lay.addWidget(self.table_layers, 2)

            self.hist_widget = WeightHistWidget()
            lay.addWidget(self.hist_widget, 1)

            # Quick vector probe + JSON import/export
            probe_box = QFrame()
            probe_box.setObjectName("PanelBox")
            play = QVBoxLayout(probe_box)
            play.setContentsMargins(10, 8, 10, 8)
            play.setSpacing(6)

            prow = QHBoxLayout()
            prow.addWidget(QLabel("RAW_PROBE_IN"))
            self.probe_in = QLineEdit("0.0, 0.0, 0.0, 0.0")
            btn_probe = QPushButton("[ EVAL VECTOR ]")
            btn_exp_json = QPushButton("[ EXPORT .JSON ]")
            btn_imp_json = QPushButton("[ IMPORT .JSON ]")
            btn_probe.clicked.connect(self._eval_raw_probe)
            btn_exp_json.clicked.connect(self._export_json)
            btn_imp_json.clicked.connect(self._import_json)
            prow.addWidget(self.probe_in, 1)
            prow.addWidget(btn_probe)
            prow.addWidget(btn_exp_json)
            prow.addWidget(btn_imp_json)
            play.addLayout(prow)

            self.lbl_probe_out = QLabel("RAW_PROBE_OUT: []")
            self.lbl_probe_out.setObjectName("MutedTag")
            play.addWidget(self.lbl_probe_out)
            lay.addWidget(probe_box)

            self.stack.addWidget(page)

        def _switch_tab(self, idx: int) -> None:
            self.stack.setCurrentIndex(idx)
            for i, b in enumerate(self.tab_buttons):
                b.setChecked(i == idx)
            if idx == 2:
                self._refresh_inspector()

        def _get_or_load_engine(self, entry: dict) -> NeuralEngine:
            key = entry["key"]
            if key not in self.engines:
                model = load_onnx_mlp(entry["path"])
                self.engines[key] = NeuralEngine(model)
            return self.engines[key]

        def _select_model(self, key: str) -> None:
            if self.worker is not None and self.worker.isRunning():
                self._set_status("STOP TRAINING BEFORE SWITCHING MODEL")
                return
            self.sim_timer.stop()
            self.btn_live_sim.setChecked(False)

            entry = next((e for e in self.model_entries if e["key"] == key), None)
            if entry is None:
                return
            self.active_key = key
            for k, btn in self.rail_buttons.items():
                btn.setChecked(k == key)

            engine = self._get_or_load_engine(entry)

            # Replace sandbox widget
            if self.active_sandbox is not None:
                self.sandbox_host.removeWidget(self.active_sandbox)
                self.active_sandbox.deleteLater()
                self.active_sandbox = None

            sb = create_sandbox(entry.get("sandbox_id", entry["id"]), engine.model.in_dim, engine.model.out_dim)
            sb.inputChanged.connect(lambda _vec: self._run_inference())
            sb.sampleCaptured.connect(self._update_captured_label)
            self.sandbox_host.addWidget(sb)
            self.active_sandbox = sb

            self.btn_live_sim.setEnabled(sb.supports_sim)
            self.btn_live_sim.setText("[ ▶ LIVE SIM ]" if sb.supports_sim else "[ NO SIM ]")
            self.lbl_sandbox_title.setText(f"[01] {entry['name']} // {entry['architecture']}")

            self.graph_widget.set_model(engine.model)
            self.sparkline.clear("REWARD" if sb.supports_rl else "ACC/ERR")
            self._update_captured_label(sb.user_sample_count())
            self._run_inference()
            self._refresh_header_and_footer()
            self._refresh_inspector()

        def _current_engine(self) -> Optional[NeuralEngine]:
            return self.engines.get(self.active_key)

        def _run_inference(self) -> None:
            eng = self._current_engine()
            sb = self.active_sandbox
            if eng is None or sb is None:
                return
            x = sb.get_input()
            y = eng.forward(x)
            sb.set_output(y)
            self.graph_widget.set_activations(eng.last_activations)
            self.output_bars.set_data(sb.output_labels(), y)
            preview = ", ".join(f"{v:+.2f}" for v in x[:10])
            suffix = " ..." if len(x) > 10 else ""
            self.lbl_tensor_preview.setText(f"IN[{len(x)}]: [{preview}{suffix}]")

        def _toggle_live_sim(self, running: bool) -> None:
            if running and self.active_sandbox and self.active_sandbox.supports_sim:
                self.btn_live_sim.setText("[ ⏸ PAUSE SIM ]")
                self.sim_timer.start()
            else:
                self.sim_timer.stop()
                if self.active_sandbox and self.active_sandbox.supports_sim:
                    self.btn_live_sim.setText("[ ▶ LIVE SIM ]")

        def _on_sim_tick(self) -> None:
            eng = self._current_engine()
            sb = self.active_sandbox
            if eng is not None and sb is not None:
                sb.step_sim(eng)
                self.graph_widget.set_activations(eng.last_activations)
                self.output_bars.set_data(sb.output_labels(), sb.last_output)

        def _update_captured_label(self, count: int) -> None:
            self.cb_train_mode.setItemText(1, f"CAPTURED SAMPLES ({count})")

        def _start_turbo_training(self) -> None:
            self.cb_speed.setCurrentIndex(self.cb_speed.count() - 1)
            if self.sp_steps.value() < 500:
                self.sp_steps.setValue(500)
            self._start_training()

        def _start_training(self) -> None:
            eng = self._current_engine()
            sb = self.active_sandbox
            if eng is None or sb is None:
                return
            if self.worker is not None and self.worker.isRunning():
                return

            mode = str(self.cb_train_mode.currentData())
            if mode == "ES_RL" and not sb.supports_rl:
                self._set_status("ES-RL MODE IS FOR CONTROL/RL MODELS (01..05); SWITCHED TO BUILT-IN TASK")
                mode = "BUILTIN_TASK"
            if mode == "CAPTURED" and sb.user_sample_count() == 0:
                QMessageBox.information(self, "NN.STUDIO", "Capture at least 1 training sample in Tab [01] first.")
                return
            if mode == "DATASET" and self.custom_dataset is None:
                QMessageBox.information(self, "NN.STUDIO", "Load a CSV or JSON dataset first using [ LOAD CSV/JSON ].")
                return

            loss_type = self.cb_loss.currentText()
            if loss_type == "AUTO":
                loss_type = "REWARD" if mode == "ES_RL" else sb.default_loss
            self.sparkline.clear("REWARD" if mode == "ES_RL" else "METRIC")

            speed_mult, headless = self.cb_speed.currentData() or (1, False)
            self._last_ui_refresh = time.monotonic()

            self.worker = TrainingWorker(
                engine=eng,
                sandbox=sb,
                mode=mode,
                optimizer=self.cb_opt.currentText(),
                loss_type="AUTO" if self.cb_loss.currentText() == "AUTO" else loss_type,
                lr=float(self.sp_lr.value()),
                batch_size=int(self.sp_batch.value()),
                total_steps=int(self.sp_steps.value()),
                custom_data=self.custom_dataset,
                speed_mult=int(speed_mult),
                headless=bool(headless),
            )
            self.worker.stepDone.connect(self._on_train_step)
            self.worker.finishedRun.connect(self._on_train_finished)
            self.worker.failedRun.connect(self._on_train_failed)

            self.btn_train_start.setEnabled(False)
            self.btn_train_turbo.setEnabled(False)
            self.btn_train_pause.setEnabled(True)
            self.btn_train_pause.setChecked(False)
            self.btn_train_stop.setEnabled(True)
            speed_tag = f"{speed_mult}X HEADLESS" if headless else f"{speed_mult}X"
            self._set_status(f"TRAINING ({mode} // {speed_tag})...")
            self.worker.start()

        def _pause_training(self, paused: bool) -> None:
            if self.worker:
                self.worker.set_paused(paused)
                self.btn_train_pause.setText("[ ▶ RESUME ]" if paused else "[ ⏸ PAUSE ]")
                self._set_status("TRAINING PAUSED" if paused else "TRAINING RESUMED")

        def _stop_training(self) -> None:
            if self.worker:
                self.worker.request_stop()

        def _on_train_step(self, step: int, loss: float, metric: float, gnorm: float, sps: float) -> None:
            self.sparkline.append_point(loss, metric)
            self.lbl_train_log.setText(
                f"STEP {step:05d} // LOSS={loss:.5f} // METRIC={metric:.4f} // |GRAD|={gnorm:.3f} // {sps:.0f} STEPS/S"
            )
            now = time.monotonic()
            is_headless = bool(self.worker and self.worker.headless)
            if not is_headless and (now - self._last_ui_refresh) >= 0.20:
                self._last_ui_refresh = now
                self._run_inference()
                self._refresh_header_and_footer()

        def _on_train_finished(self, msg: str) -> None:
            self.btn_train_start.setEnabled(True)
            self.btn_train_turbo.setEnabled(True)
            self.btn_train_pause.setEnabled(False)
            self.btn_train_pause.setChecked(False)
            self.btn_train_pause.setText("[ ⏸ PAUSE ]")
            self.btn_train_stop.setEnabled(False)
            self._run_inference()
            self._refresh_header_and_footer()
            self._refresh_inspector()
            self._set_status(msg)

        def _on_train_failed(self, err: str) -> None:
            self._on_train_finished(f"ERROR: {err}")
            QMessageBox.warning(self, "Training Error", err)

        def _undo_weights(self) -> None:
            eng = self._current_engine()
            if eng and eng.undo():
                self._run_inference()
                self._refresh_header_and_footer()
                self._refresh_inspector()
                self._set_status("REVERTED LAST WEIGHT SNAPSHOT")

        def _revert_baseline(self) -> None:
            eng = self._current_engine()
            if eng:
                eng.reset_to_baseline()
                self._run_inference()
                self._refresh_header_and_footer()
                self._refresh_inspector()
                self._set_status("RESTORED BASELINE CHECKPOINT")

        def _reinit_weights(self) -> None:
            eng = self._current_engine()
            if eng:
                eng.reinit_xavier()
                self._run_inference()
                self._refresh_header_and_footer()
                self._refresh_inspector()
                self._set_status("RE-INITIALIZED WEIGHTS (XAVIER/HE)")

        def _load_external_dataset(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Load Supervised Dataset (CSV or JSON)",
                str(self.user_root),
                "Dataset Files (*.csv *.json)",
            )
            if not path:
                return
            try:
                X, Y = load_dataset_file(path, eng.model.in_dim, eng.model.out_dim)
                self.custom_dataset = (X, Y)
                self.custom_dataset_name = Path(path).name
                self.cb_train_mode.setItemText(2, f"DATASET: {self.custom_dataset_name} ({len(X)})")
                self.cb_train_mode.setCurrentIndex(2)
                self._set_status(f"LOADED DATASET {self.custom_dataset_name} [{len(X)} ROWS]")
            except Exception as exc:
                QMessageBox.warning(self, "Dataset Load Error", str(exc))

        def dragEnterEvent(self, event) -> None:  # noqa: N802
            if event.mimeData().hasUrls():
                for url in event.mimeData().urls():
                    if url.toLocalFile().lower().endswith(".onnx"):
                        event.acceptProposedAction()
                        return
            event.ignore()

        def dropEvent(self, event) -> None:  # noqa: N802
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if local.lower().endswith(".onnx"):
                    self._load_external_onnx(local, auto_sim=True)
                    break

        def _load_external_onnx(self, path: str, auto_sim: bool = True) -> None:
            try:
                model = load_onnx_mlp(path)
                p = Path(path)
                detected_id = detect_sandbox_id(model, p.name)
                sb_name = SANDBOX_NAMES.get(detected_id, "GENERIC_TENSOR")
                key = f"C{len(self.model_entries) + 1:02d}"
                entry = {
                    "key": key,
                    "id": key,
                    "sandbox_id": detected_id,
                    "name": p.stem.upper(),
                    "category": f"ONNX // {sb_name}",
                    "architecture": f"{len(model.layers)}-LAYER MLP",
                    "path": str(p),
                }
                self.model_entries.append(entry)
                self.engines[key] = NeuralEngine(model)
                self._add_rail_button(entry)
                self._select_model(key)
                self._switch_tab(0)
                if auto_sim and self.active_sandbox and self.active_sandbox.supports_sim:
                    self.btn_live_sim.setChecked(True)
                    self._set_status(f"LOADED {p.name} -> AUTO SANDBOX: {sb_name} [LIVE SIM ACTIVE]")
                else:
                    self._set_status(f"LOADED ONNX: {p.name} -> SANDBOX: {sb_name}")
            except Exception as exc:
                QMessageBox.warning(self, "ONNX Load Error", str(exc))

        def _open_custom_onnx(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Open ONNX Model", str(self.user_root), "ONNX Models (*.onnx)"
            )
            if not path:
                return
            self._load_external_onnx(path, auto_sim=True)

        def _save_current_onnx(self) -> None:
            eng = self._current_engine()
            entry = next((e for e in self.model_entries if e["key"] == self.active_key), None)
            if not eng or not entry:
                return
            target = Path(entry["path"])
            # When running from frozen PyInstaller temp _MEIPASS, redirect default save to writable trained_models/
            if getattr(sys, "frozen", False) and str(self.bundle_root) in str(target):
                target = self.user_root / "trained_models" / target.name
            try:
                save_onnx_mlp(eng.model, target)
                eng.mark_saved()
                self._refresh_header_and_footer()
                self._set_status(f"SAVED ONNX CHECKPOINT -> {target}")
            except Exception as exc:
                QMessageBox.warning(self, "Save Error", str(exc))

        def _save_as_onnx(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            default_dir = self.user_root / "trained_models"
            default_name = Path(eng.model.source_path or "model.onnx").name
            path, _ = QFileDialog.getSaveFileName(
                self, "Export ONNX Checkpoint", str(default_dir / default_name), "ONNX Models (*.onnx)"
            )
            if not path:
                return
            try:
                save_onnx_mlp(eng.model, path)
                eng.mark_saved()
                self._refresh_header_and_footer()
                self._set_status(f"EXPORTED ONNX -> {Path(path).name}")
            except Exception as exc:
                QMessageBox.warning(self, "Export Error", str(exc))

        def _export_json(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Weights JSON", str(self.user_root / "weights.json"), "JSON (*.json)"
            )
            if not path:
                return
            export_weights_json(eng.model, path)
            self._set_status(f"EXPORTED JSON -> {Path(path).name}")

        def _import_json(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            path, _ = QFileDialog.getOpenFileName(
                self, "Import Weights JSON", str(self.user_root), "JSON (*.json)"
            )
            if not path:
                return
            try:
                eng.push_snapshot()
                eng.model = import_weights_json(path, template=eng.model)
                eng.reset_optimizer()
                eng.modified = True
                self._run_inference()
                self._refresh_header_and_footer()
                self._refresh_inspector()
                self._set_status(f"IMPORTED JSON WEIGHTS <- {Path(path).name}")
            except Exception as exc:
                QMessageBox.warning(self, "Import JSON Error", str(exc))

        def _eval_raw_probe(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            parts = [p.strip() for p in self.probe_in.text().split(",") if p.strip()]
            vec = np.zeros(eng.model.in_dim, dtype=np.float32)
            for i, p in enumerate(parts[: eng.model.in_dim]):
                try:
                    vec[i] = float(p)
                except ValueError:
                    pass
            out = eng.forward(vec)
            self.lbl_probe_out.setText(
                f"RAW_PROBE_OUT[{len(out)}]: [{', '.join(f'{v:+.4f}' for v in out[:16])}]"
            )

        def _refresh_inspector(self) -> None:
            eng = self._current_engine()
            if not eng:
                return
            stats = eng.layer_stats()
            self.table_layers.setRowCount(len(stats))
            for r, st in enumerate(stats):
                vals = [
                    st.name,
                    st.shape,
                    str(st.params),
                    st.activation,
                    f"{st.w_min:+.4f}",
                    f"{st.w_max:+.4f}",
                    f"{st.w_std:.4f}",
                    f"{st.w_l2:.3f}",
                ]
                for c, v in enumerate(vals):
                    item = QTableWidgetItem(v)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table_layers.setItem(r, c, item)
            self.hist_widget.set_weights(eng.flat_weights())

        def _refresh_header_and_footer(self) -> None:
            eng = self._current_engine()
            entry = next((e for e in self.model_entries if e["key"] == self.active_key), None)
            if not eng or not entry:
                return
            dirty = "MODIFIED*" if eng.modified else "SYNCED"
            self.lbl_active_model.setText(
                f"[{entry['id']}] {entry['name']} // IN:{eng.model.in_dim} OUT:{eng.model.out_dim} // {dirty}"
            )
            self.lbl_params.setText(f"PARAMS: {eng.model.total_params:,}")
            self.lbl_steps.setText(f"TRAIN_STEPS: {eng.total_steps}")
            self.btn_undo.setEnabled(eng.can_undo())

        def _set_status(self, text: str) -> None:
            self.lbl_status.setText(text.upper())

    app = QApplication(sys.argv)
    app.setStyleSheet(BRUTALIST_QSS)
    win = MainWindow(initial_onnx=initial_onnx)
    win.show()
    return app.exec()


def main() -> int:
    if "--self-test" in sys.argv:
        return run_self_test()
    initial_onnx = next((arg for arg in sys.argv[1:] if arg.lower().endswith(".onnx")), None)
    return launch_gui(initial_onnx=initial_onnx)


if __name__ == "__main__":
    raise SystemExit(main())
