# `/models/` — Pre-Trained Neural Network Weights Directory

Drop your compiled lightweight model files (`.onnx`, `.pth`, or `.json`) directly into this directory so visitors can download them from GitHub Pages.

## Expected Filenames

The static hub reads `models.json` in the repository root. By default, each `[ DOWNLOAD MODEL ↓ ]` button resolves to `./models/<filename>`:

| ID | Model Name | Default File Path | Format |
| :--- | :--- | :--- | :--- |
| `01` | `INVERTED_PENDULUM_RL` | `./models/inverted_pendulum_rl.onnx` | `.ONNX / .PTH` |
| `02` | `BIPEDAL_WALKER_3D` | `./models/bipedal_walker_3d.onnx` | `.ONNX / .PTH` |
| `03` | `FOV_MAZE_EXPLORER` | `./models/fov_maze_explorer.onnx` | `.ONNX / .JSON` |
| `04` | `RAYCAST_DRIVER_NET` | `./models/raycast_driver_net.onnx` | `.ONNX / .PTH` |
| `05` | `LANDER_THRUSTER_AI` | `./models/lander_thruster_ai.onnx` | `.ONNX / .PTH` |
| `06` | `CHESS_EVAL_MATRIX` | `./models/chess_eval_matrix.onnx` | `.ONNX / .PTH` |
| `07` | `SYMBOL_VISION_CNN` | `./models/symbol_vision_cnn.onnx` | `.ONNX / .PTH` |
| `08` | `VOICE_CMD_SPECTRO` | `./models/voice_cmd_spectro.onnx` | `.ONNX / .PTH` |
| `09` | `INTENT_SENTIMENT_NLP` | `./models/intent_sentiment_nlp.onnx` | `.ONNX / .JSON` |
| `10` | `SEQUENCE_TREND_MLP` | `./models/sequence_trend_mlp.onnx` | `.ONNX / .JSON` |

## Using GitHub Releases Instead of Committed Binaries

For larger checkpoints, upload your weights to a GitHub Release and update the corresponding `downloadUrl` field in `../models.json`:

```json
"downloadUrl": "https://github.com/<user>/<repo>/releases/download/v1.0/bipedal_walker_3d.onnx"
```

Note: Remember to keep the `FALLBACK_MODELS` array in `../app.js` synchronized if you also want `file://` local previews to reflect your updated URLs.
