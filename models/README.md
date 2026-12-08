# `/models/` — Pre-Trained Neural Network Weights Directory

Drop your compiled lightweight model files (`.onnx`, `.pth`, or `.json`) directly into this directory so visitors can download them from GitHub Pages.

## Expected Filenames

The static hub reads `models.json` in the repository root. Base weights resolve to `./models/<filename>` and locally pre-trained weights resolve to `./models/trained/<filename>`:

| ID | Model Name | Base Path | Pre-Trained Path | Format |
| :--- | :--- | :--- | :--- | :--- |
| `01` | `INVERTED_PENDULUM_RL` | `./models/inverted_pendulum_rl.onnx` | `./models/trained/inverted_pendulum_rl_trained.onnx` | `.ONNX` |
| `02` | `BIPEDAL_WALKER_3D` | `./models/bipedal_walker_3d.onnx` | `./models/trained/bipedal_walker_3d_trained.onnx` | `.ONNX` |
| `03` | `FOV_MAZE_EXPLORER` | `./models/fov_maze_explorer.onnx` | `./models/trained/fov_maze_explorer_trained.onnx` | `.ONNX` |
| `04` | `RAYCAST_DRIVER_NET` | `./models/raycast_driver_net.onnx` | `./models/trained/raycast_driver_net_trained.onnx` | `.ONNX` |
| `05` | `LANDER_THRUSTER_AI` | `./models/lander_thruster_ai.onnx` | `./models/trained/lander_thruster_ai_trained.onnx` | `.ONNX` |
| `06` | `CHESS_EVAL_MATRIX` | `./models/chess_eval_matrix.onnx` | `./models/trained/chess_eval_matrix_trained.onnx` | `.ONNX` |
| `07` | `SYMBOL_VISION_CNN` | `./models/symbol_vision_cnn.onnx` | `./models/trained/symbol_vision_cnn_trained.onnx` | `.ONNX` |
| `08` | `VOICE_CMD_SPECTRO` | `./models/voice_cmd_spectro.onnx` | `./models/trained/voice_cmd_spectro_trained.onnx` | `.ONNX` |
| `09` | `INTENT_SENTIMENT_NLP` | `./models/intent_sentiment_nlp.onnx` | `./models/trained/intent_sentiment_nlp_trained.onnx` | `.ONNX` |
| `10` | `SEQUENCE_TREND_MLP` | `./models/sequence_trend_mlp.onnx` | `./models/trained/sequence_trend_mlp_trained.onnx` | `.ONNX` |

## Using GitHub Releases Instead of Committed Binaries

For larger checkpoints, upload your weights to a GitHub Release and update the corresponding `downloadUrl` field in `../models.json`:

```json
"downloadUrl": "https://github.com/<user>/<repo>/releases/download/v1.0/bipedal_walker_3d.onnx"
```

Note: Remember to keep the `FALLBACK_MODELS` array in `../app.js` synchronized if you also want `file://` local previews to reflect your updated URLs.
