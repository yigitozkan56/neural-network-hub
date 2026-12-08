# NN.STUDIO // Compact Neural Network Workbench

Monochrome Brutalist desktop workbench for testing, running live simulations, and continuing training on the 10 pre-trained `.onnx` models (plus any custom `.onnx` MLP).

## Features

- **[01] TEST & SANDBOX**: Dedicated interactive sandboxes for all 10 models (Cart-Pole physics, Bipedal gait, Cone-FOV maze editor, Raycast circuit driver, Rocket lander, 8x8 Chess board, 28x28 Symbol draw pad, 40x32 Mel-Spectrogram + `.wav` loader, 64D NLP prompt tester, and 16-step Sequence forecaster) with live neural activation graph.
- **[02] CONTINUE TRAINING**: Persistent `Adam` / `SGD` backpropagation and Antithetic Evolution Strategies (`ES-RL`) directly on the loaded `.onnx` weights using built-in task generators, user-captured sandbox samples, or external `.csv`/`.json` datasets — with live pause/resume, undo snapshots, baseline revert, and Xavier re-init.
- **[03] TENSOR I/O & WEIGHTS**: Layer-by-layer statistics, weight histogram, raw vector probe, and lossless `.onnx` + `.json` checkpoint export/import with zero heavy runtime dependencies (`PyQt6` + `numpy` only).

## Run From Source

```bash
pip install -r studio/requirements.txt
python studio/nn_studio.py
```

Run headless verification across all 10 `.onnx` models:

```bash
python studio/nn_studio.py --self-test
```
