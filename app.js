'use strict';

(() => {
  /* ========================================================================
     1. INLINE FALLBACK MODEL MANIFEST (Supports file:// local opening)
     ======================================================================== */
  const FALLBACK_MANIFEST = {
    version: '1.0',
    repository: 'https://github.com/yigitozkan56/neural-network-hub',
    models: [
      {
        id: '01',
        name: 'INVERTED_PENDULUM_RL',
        category: 'CONTROL & PHYSICS',
        summary:
          'Multi-tier balance control via lateral wheel acceleration. Stabilizes an inverted cart-pole system against continuous impulse disturbances.',
        inputSpec: '4x Cart/Pole Kinematics (x, ẋ, θ, θ̇)',
        outputSpec: '1x Lateral Wheel Torque / Accel',
        architecture: 'PPO Actor-Critic MLP',
        params: '14.2K',
        format: '.ONNX / .PTH',
        size: '57 KB',
        filename: 'inverted_pendulum_rl.onnx',
        downloadUrl: './models/inverted_pendulum_rl.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'STATE', nodes: 4, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 6, shape: 'circle' },
            { label: 'ACT', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: '02',
        name: 'BIPEDAL_WALKER_3D',
        category: 'CONTROL & PHYSICS',
        summary:
          'Joint-angle & gravity-sensor locomotion agent. Synthesizes coordinated bipedal gait cycles across uneven dynamic terrain.',
        inputSpec: '14x 3D IMU + Terrain Grad + Yaw',
        outputSpec: '6x Hip / Knee / Ankle Torques',
        architecture: 'SAC Continuous Policy',
        params: '64.8K',
        format: '.ONNX / .PTH',
        size: '254 KB',
        filename: 'bipedal_walker_3d.onnx',
        downloadUrl: './models/bipedal_walker_3d.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'IMU', nodes: 6, shape: 'circle' },
            { label: 'ENC', nodes: 7, shape: 'circle' },
            { label: 'POL', nodes: 7, shape: 'circle' },
            { label: 'SERVO', nodes: 4, shape: 'circle' }
          ]
        }
      },
      {
        id: '03',
        name: 'FOV_MAZE_EXPLORER',
        category: 'CONTROL & PHYSICS',
        summary:
          'Partial-observability cone-vision navigation bot. Maps occluded corridors using recurrent short-term spatial memory.',
        inputSpec: '7x Cone-FOV Depth + Heading',
        outputSpec: '3x Discrete Turn / Forward',
        architecture: 'GRU-DQN Navigator',
        params: '31.5K',
        format: '.ONNX / .JSON',
        size: '123 KB',
        filename: 'fov_maze_explorer.onnx',
        downloadUrl: './models/fov_maze_explorer.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'FOV', nodes: 5, shape: 'circle' },
            { label: 'MEM', nodes: 6, shape: 'circle' },
            { label: 'VAL', nodes: 5, shape: 'circle' },
            { label: 'MOVE', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: '04',
        name: 'RAYCAST_DRIVER_NET',
        category: 'CONTROL & PHYSICS',
        summary:
          '5-beam distance sensor obstacle avoidance controller. Executes high-frequency steering and throttle modulation on tight circuits.',
        inputSpec: '5x Raycast Distance + Speed',
        outputSpec: '2x Steering / Throttle',
        architecture: 'DDPG Control Net',
        params: '9.6K',
        format: '.ONNX / .PTH',
        size: '38 KB',
        filename: 'raycast_driver_net.onnx',
        downloadUrl: './models/raycast_driver_net.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'RAYS', nodes: 5, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 4, shape: 'circle' },
            { label: 'CTRL', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: '05',
        name: 'LANDER_THRUSTER_AI',
        category: 'CONTROL & PHYSICS',
        summary:
          '2D/3D velocity & tilt rocket landing controller. Optimizes fuel expenditure for zero-bounce vertical touchdown inside target pads.',
        inputSpec: '6x Pos / Vel / Tilt Telemetry',
        outputSpec: '3x Main + Gimbal Thrusters',
        architecture: 'TD3 Guidance Net',
        params: '28.4K',
        format: '.ONNX / .PTH',
        size: '111 KB',
        filename: 'lander_thruster_ai.onnx',
        downloadUrl: './models/lander_thruster_ai.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'TELEM', nodes: 6, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 5, shape: 'circle' },
            { label: 'BURN', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: '06',
        name: 'CHESS_EVAL_MATRIX',
        category: 'NLP & STRATEGY',
        summary:
          'Board-state probability & move-scoring engine. Evaluates positional advantage and candidate move priors without deep brute-force trees.',
        inputSpec: '64x Piece-Square Tensor',
        outputSpec: '2x Win Prob + Policy Score',
        architecture: 'Residual Policy-Value Net',
        params: '118K',
        format: '.ONNX / .PTH',
        size: '464 KB',
        filename: 'chess_eval_matrix.onnx',
        downloadUrl: './models/chess_eval_matrix.onnx',
        networkGraph: {
          type: 'strategy',
          layers: [
            { label: 'BOARD', nodes: 6, shape: 'square' },
            { label: 'RES1', nodes: 7, shape: 'square' },
            { label: 'EVAL', nodes: 5, shape: 'circle' },
            { label: 'HEAD', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: '07',
        name: 'SYMBOL_VISION_CNN',
        category: 'VISION & AUDIO',
        summary:
          'Pixel-matrix handwriting & gesture classifier. Extracts spatial edges and stroke curvature across normalized monochrome patches.',
        inputSpec: '28x28 Grayscale Matrix',
        outputSpec: '36x Symbol Class Logits',
        architecture: 'Depthwise 2D-CNN',
        params: '42.1K',
        format: '.ONNX / .PTH',
        size: '176 KB',
        filename: 'symbol_vision_cnn.onnx',
        downloadUrl: './models/symbol_vision_cnn.onnx',
        networkGraph: {
          type: 'cnn',
          layers: [
            { label: 'PIX', nodes: 5, shape: 'square' },
            { label: 'CONV', nodes: 6, shape: 'square' },
            { label: 'DENSE', nodes: 5, shape: 'circle' },
            { label: 'CLASS', nodes: 4, shape: 'circle' }
          ]
        }
      },
      {
        id: '08',
        name: 'VOICE_CMD_SPECTRO',
        category: 'VISION & AUDIO',
        summary:
          'Local spectrogram wake-word & command recognizer. Performs ultra-low-latency keyword spotting on quantized frequency frames.',
        inputSpec: '40x32 Mel-Spectrogram',
        outputSpec: '12x Command Probabilities',
        architecture: 'DS-CNN Audio Classifier',
        params: '36.7K',
        format: '.ONNX / .PTH',
        size: '145 KB',
        filename: 'voice_cmd_spectro.onnx',
        downloadUrl: './models/voice_cmd_spectro.onnx',
        networkGraph: {
          type: 'cnn',
          layers: [
            { label: 'MEL', nodes: 5, shape: 'square' },
            { label: 'SPEC', nodes: 6, shape: 'square' },
            { label: 'POOL', nodes: 4, shape: 'circle' },
            { label: 'CMD', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: '09',
        name: 'INTENT_SENTIMENT_NLP',
        category: 'NLP & STRATEGY',
        summary:
          'Lightweight text classification & toxicity filter. Scores semantic intent, polarity, and safety flags in edge-deployable sub-millisecond passes.',
        inputSpec: '64x Token Embeddings',
        outputSpec: '3x Intent / Sentiment / Safety',
        architecture: 'Tiny-Transformer Encoder',
        params: '92.0K',
        format: '.ONNX / .JSON',
        size: '360 KB',
        filename: 'intent_sentiment_nlp.onnx',
        downloadUrl: './models/intent_sentiment_nlp.onnx',
        networkGraph: {
          type: 'nlp',
          layers: [
            { label: 'TOK', nodes: 5, shape: 'circle' },
            { label: 'ATTN', nodes: 6, shape: 'circle' },
            { label: 'FFN', nodes: 6, shape: 'circle' },
            { label: 'LOGIT', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: '10',
        name: 'SEQUENCE_TREND_MLP',
        category: 'NLP & STRATEGY',
        summary:
          'Time-series numerical forecasting network. Captures non-linear temporal momentum and cyclic regime shifts across sliding windows.',
        inputSpec: '16x Sliding Window Values',
        outputSpec: '4-Step Forecast Vector',
        architecture: 'Residual N-BEATS MLP',
        params: '22.9K',
        format: '.ONNX / .JSON',
        size: '90 KB',
        filename: 'sequence_trend_mlp.onnx',
        downloadUrl: './models/sequence_trend_mlp.onnx',
        networkGraph: {
          type: 'mlp',
          layers: [
            { label: 'WIN', nodes: 6, shape: 'circle' },
            { label: 'BLK1', nodes: 7, shape: 'circle' },
            { label: 'BLK2', nodes: 5, shape: 'circle' },
            { label: 'PRED', nodes: 4, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T01',
        baseId: '01',
        trained: true,
        name: 'INVERTED_PENDULUM_RL [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 750-step LQR-distilled cart-pole controller (ALIVE_STEPS: 300/300, MSE: 0.0015). Stabilizes immediately upon opening in NN.STUDIO live simulation.',
        inputSpec: '4x Cart/Pole Kinematics (x, ẋ, θ, θ̇)',
        outputSpec: '1x Lateral Wheel Torque / Accel',
        architecture: 'PPO Actor-Critic MLP (Pre-Trained)',
        params: '14.4K',
        format: '.ONNX // TRAINED',
        size: '57 KB',
        filename: 'inverted_pendulum_rl_trained.onnx',
        downloadUrl: './models/trained/inverted_pendulum_rl_trained.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'STATE', nodes: 4, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 6, shape: 'circle' },
            { label: 'ACT', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T02',
        baseId: '02',
        trained: true,
        name: 'BIPEDAL_WALKER_3D [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 950-step 3D terrain locomotion & balance policy (ALIVE_3D: 300/300, DIST: 15.81m, MSE: 0.0011). Walks across undulating 3D hills, recovers from 3D pitch/roll impulses, and tracks the corridor.',
        inputSpec: '14x 3D IMU + Terrain Grad + Yaw',
        outputSpec: '6x Hip / Knee / Ankle Torques',
        architecture: 'SAC Continuous Policy (Pre-Trained)',
        params: '64.9K',
        format: '.ONNX // TRAINED',
        size: '254 KB',
        filename: 'bipedal_walker_3d_trained.onnx',
        downloadUrl: './models/trained/bipedal_walker_3d_trained.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'IMU', nodes: 6, shape: 'circle' },
            { label: 'ENC', nodes: 7, shape: 'circle' },
            { label: 'POL', nodes: 7, shape: 'circle' },
            { label: 'SERVO', nodes: 4, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T03',
        baseId: '03',
        trained: true,
        name: 'FOV_MAZE_EXPLORER [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 900-step corridor navigation policy (VAL_ACC: 95.0%). Avoids front/side walls using 5-beam FOV depth sensors and steers toward the maze goal.',
        inputSpec: '7x Cone-FOV Depth + Heading',
        outputSpec: '3x Discrete Turn / Forward',
        architecture: 'GRU-DQN Navigator (Pre-Trained)',
        params: '31.3K',
        format: '.ONNX // TRAINED',
        size: '123 KB',
        filename: 'fov_maze_explorer_trained.onnx',
        downloadUrl: './models/trained/fov_maze_explorer_trained.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'FOV', nodes: 5, shape: 'circle' },
            { label: 'MEM', nodes: 6, shape: 'circle' },
            { label: 'VAL', nodes: 5, shape: 'circle' },
            { label: 'MOVE', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T04',
        baseId: '04',
        trained: true,
        name: 'RAYCAST_DRIVER_NET [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 850-step autonomous track controller (LAP_STEPS: 250/250, DIST: 6.84). Executes continuous high-speed laps around the closed-loop circuit.',
        inputSpec: '5x Raycast Distance + Speed',
        outputSpec: '2x Steering / Throttle',
        architecture: 'DDPG Control Net (Pre-Trained)',
        params: '9.7K',
        format: '.ONNX // TRAINED',
        size: '39 KB',
        filename: 'raycast_driver_net_trained.onnx',
        downloadUrl: './models/trained/raycast_driver_net_trained.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'RAYS', nodes: 5, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 4, shape: 'circle' },
            { label: 'CTRL', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T05',
        baseId: '05',
        trained: true,
        name: 'LANDER_THRUSTER_AI [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 850-step rocket descent guidance net (VAL_MSE: 0.0022). Centers lateral drift (X: -0.06) and stabilizes vertical descent velocity (VY: -0.02).',
        inputSpec: '6x Pos / Vel / Tilt Telemetry',
        outputSpec: '3x Main + Gimbal Thrusters',
        architecture: 'TD3 Guidance Net (Pre-Trained)',
        params: '28.3K',
        format: '.ONNX // TRAINED',
        size: '111 KB',
        filename: 'lander_thruster_ai_trained.onnx',
        downloadUrl: './models/trained/lander_thruster_ai_trained.onnx',
        networkGraph: {
          type: 'rl',
          layers: [
            { label: 'TELEM', nodes: 6, shape: 'circle' },
            { label: 'H1', nodes: 6, shape: 'circle' },
            { label: 'H2', nodes: 5, shape: 'circle' },
            { label: 'BURN', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T06',
        baseId: '06',
        trained: true,
        name: 'CHESS_EVAL_MATRIX [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 950-step chess board evaluator (VAL_MSE: 0.0006, START=0.50, +WQ=0.79). Powers tactical AI self-play inside NN.STUDIO live chess simulation.',
        inputSpec: '64x Piece-Square Tensor',
        outputSpec: '2x Win Prob + Policy Score',
        architecture: 'Residual Policy-Value Net (Pre-Trained)',
        params: '118.7K',
        format: '.ONNX // TRAINED',
        size: '464 KB',
        filename: 'chess_eval_matrix_trained.onnx',
        downloadUrl: './models/trained/chess_eval_matrix_trained.onnx',
        networkGraph: {
          type: 'strategy',
          layers: [
            { label: 'BOARD', nodes: 6, shape: 'square' },
            { label: 'RES1', nodes: 7, shape: 'square' },
            { label: 'EVAL', nodes: 5, shape: 'circle' },
            { label: 'HEAD', nodes: 2, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T07',
        baseId: '07',
        trained: true,
        name: 'SYMBOL_VISION_CNN [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 1000-step 36-class OCR classifier (VAL_ACC: 100.0%). Recognizes digits 0-9 and letters A-Z with shift and noise robustness on the 28x28 draw pad.',
        inputSpec: '28x28 Grayscale Matrix',
        outputSpec: '36x Symbol Class Logits',
        architecture: 'Depthwise 2D-CNN (Pre-Trained)',
        params: '44.9K',
        format: '.ONNX // TRAINED',
        size: '176 KB',
        filename: 'symbol_vision_cnn_trained.onnx',
        downloadUrl: './models/trained/symbol_vision_cnn_trained.onnx',
        networkGraph: {
          type: 'cnn',
          layers: [
            { label: 'PIX', nodes: 5, shape: 'square' },
            { label: 'CONV', nodes: 6, shape: 'square' },
            { label: 'DENSE', nodes: 5, shape: 'circle' },
            { label: 'CLASS', nodes: 4, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T08',
        baseId: '08',
        trained: true,
        name: 'VOICE_CMD_SPECTRO [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 700-step 12-command spectrogram recognizer (VAL_ACC: 100.0%). Spots UP/DOWN/LEFT/RIGHT/GO/STOP/YES/NO/ON/OFF/START/HALT in live audio streams.',
        inputSpec: '40x32 Mel-Spectrogram',
        outputSpec: '12x Command Probabilities',
        architecture: 'DS-CNN Audio Classifier (Pre-Trained)',
        params: '37.0K',
        format: '.ONNX // TRAINED',
        size: '145 KB',
        filename: 'voice_cmd_spectro_trained.onnx',
        downloadUrl: './models/trained/voice_cmd_spectro_trained.onnx',
        networkGraph: {
          type: 'cnn',
          layers: [
            { label: 'MEL', nodes: 5, shape: 'square' },
            { label: 'SPEC', nodes: 6, shape: 'square' },
            { label: 'POOL', nodes: 4, shape: 'circle' },
            { label: 'CMD', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T09',
        baseId: '09',
        trained: true,
        name: 'INTENT_SENTIMENT_NLP [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 650-step EN/TR intent, sentiment & safety classifier (BIT_ACC: 100.0%). Filters unsafe/exploit payloads and routes commands in real-time text streams.',
        inputSpec: '64x Token Embeddings',
        outputSpec: '3x Intent / Sentiment / Safety',
        architecture: 'Tiny-Transformer Encoder (Pre-Trained)',
        params: '92.0K',
        format: '.ONNX // TRAINED',
        size: '360 KB',
        filename: 'intent_sentiment_nlp_trained.onnx',
        downloadUrl: './models/trained/intent_sentiment_nlp_trained.onnx',
        networkGraph: {
          type: 'nlp',
          layers: [
            { label: 'TOK', nodes: 5, shape: 'circle' },
            { label: 'ATTN', nodes: 6, shape: 'circle' },
            { label: 'FFN', nodes: 6, shape: 'circle' },
            { label: 'LOGIT', nodes: 3, shape: 'circle' }
          ]
        }
      },
      {
        id: 'T10',
        baseId: '10',
        trained: true,
        name: 'SEQUENCE_TREND_MLP [TRAINED]',
        category: 'EĞİTİLMİŞ VERSİYONLAR',
        summary:
          'Pre-trained 850-step 4-horizon forecaster (VAL_MAE: 0.0136). Tracks dual-harmonic waves, trends, damped oscillations, and step regimes in live stream mode.',
        inputSpec: '16x Sliding Window Values',
        outputSpec: '4-Step Forecast Vector',
        architecture: 'Residual N-BEATS MLP (Pre-Trained)',
        params: '22.9K',
        format: '.ONNX // TRAINED',
        size: '90 KB',
        filename: 'sequence_trend_mlp_trained.onnx',
        downloadUrl: './models/trained/sequence_trend_mlp_trained.onnx',
        networkGraph: {
          type: 'mlp',
          layers: [
            { label: 'WIN', nodes: 6, shape: 'circle' },
            { label: 'BLK1', nodes: 7, shape: 'circle' },
            { label: 'BLK2', nodes: 5, shape: 'circle' },
            { label: 'PRED', nodes: 4, shape: 'circle' }
          ]
        }
      }
    ]
  };

  /* ========================================================================
     2. WIKI TERMINOLOGY DATA (7 ESSENTIAL CONCEPTS)
     ======================================================================== */
  const WIKI_TERMS = [
    {
      index: '01',
      term: 'Neuron (Node)',
      shortTag: 'ATOMIC UNIT',
      formula: 'a = f( wᵀx + b )',
      summary:
        'The fundamental computational cell of a neural network. It receives numerical signals from upstream connections, aggregates them into a weighted sum, adds an offset, and outputs an activated scalar.',
      mathRole:
        'Computes an affine projection of an input vector x followed by an element-wise non-linear scalar mapping f(·).',
      useCase:
        'Feature detectors in vision layers, policy decision units in robotics, and token projection heads in transformers.',
      diagramType: 'neuron'
    },
    {
      index: '02',
      term: 'Weights & Bias',
      shortTag: 'LEARNABLE PARAMS',
      formula: 'z = Σ( wᵢ · xᵢ ) + b',
      summary:
        'Weights (w) control the strength and polarity of every synaptic connection, while bias (b) shifts the activation threshold independent of input magnitude.',
      mathRole:
        'Weights orient the separating hyperplane in feature space; bias translates that hyperplane away from the origin.',
      useCase:
        'Stored inside .onnx / .pth files—the exact numerical matrices updated during training and downloaded for inference.',
      diagramType: 'weights'
    },
    {
      index: '03',
      term: 'Activation Function (ReLU / Sigmoid)',
      shortTag: 'NON-LINEARITY',
      formula: 'ReLU(z) = max(0, z)  |  σ(z) = 1 / (1 + e⁻ᶻ)',
      summary:
        'Without activation functions, stacked layers collapse into a single linear equation. Activations bend decision boundaries so networks can approximate arbitrary curves.',
      mathRole:
        'ReLU enforces sparse, gradient-friendly gating above zero; Sigmoid squashes unbounded logits into smooth probabilities in (0, 1).',
      useCase:
        'ReLU/GELU power hidden layers in CNNs and MLPs; Sigmoid/Softmax sit at output heads for probability & multi-class scoring.',
      diagramType: 'activation'
    },
    {
      index: '04',
      term: 'Epoch & Learning Rate',
      shortTag: 'TRAINING DYNAMICS',
      formula: 'θₜ₊₁ = θₜ − η · ∇L(θₜ)',
      summary:
        'An epoch is one complete pass over the entire training dataset. The learning rate (η) scales the step size taken opposite the loss gradient during each update.',
      mathRole:
        'Too large an η causes gradient divergence; too small an η traps optimization in slow plateaus across epochs.',
      useCase:
        'Cosine-annealed learning rate schedules stabilize reinforcement learning policies and compact image classifiers.',
      diagramType: 'epoch'
    },
    {
      index: '05',
      term: 'CNN (Computer Vision)',
      shortTag: 'SPATIAL KERNELS',
      formula: '(I * K)(i, j) = Σₘ Σₙ I(i+m, j+n) · K(m, n)',
      summary:
        'Convolutional Neural Networks slide small learnable filter kernels across 2D grids (pixels or audio spectrograms) to detect edges, textures, and geometric motifs.',
      mathRole:
        'Parameter sharing and local receptive fields achieve translation equivariance with a fraction of dense MLP weights.',
      useCase:
        'Handwritten digit/symbol classification (SYMBOL_VISION_CNN) and Mel-spectrogram wake-word spotting (VOICE_CMD_SPECTRO).',
      diagramType: 'cnn'
    },
    {
      index: '06',
      term: 'NLP (Language)',
      shortTag: 'TOKEN SEQUENCE',
      formula: 'Attn(Q, K, V) = softmax( QKᵀ / √dₖ ) · V',
      summary:
        'Natural Language Processing maps discrete text into dense semantic embeddings, allowing networks to weigh contextual relationships across words and sentences.',
      mathRole:
        'Self-attention computes pairwise compatibility scores between query and key vectors to route contextual meaning.',
      useCase:
        'Intent routing, sentiment polarity scoring, and real-time edge toxicity filtering (INTENT_SENTIMENT_NLP).',
      diagramType: 'nlp'
    },
    {
      index: '07',
      term: 'Reinforcement Learning (Control & Physics)',
      shortTag: 'POLICY LOOP',
      formula: 'J(π) = E_τ [ Σ γᵗ · r(sₜ, aₜ) ]',
      summary:
        'An agent learns by interacting directly with a simulated or physical environment, receiving scalar rewards for stable control and adjusting its action policy.',
      mathRole:
        'Maximizes expected discounted cumulative reward over trajectories via Actor-Critic policy gradients or Q-value estimation.',
      useCase:
        'Cart-pole balance (INVERTED_PENDULUM_RL), 3D bipedal gait synthesis, raycast autonomous driving, and thruster landing.',
      diagramType: 'rl'
    }
  ];

  const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ========================================================================
     3. HERO 3D PARAMETER CUBE TUNNEL & MIST WAVE ENGINE
     ======================================================================== */
  class HeroTunnelEngine {
    constructor(canvas, hudEls) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d', { alpha: false });
      this.hudPhase = hudEls.phase;
      this.hudCam = hudEls.cam;
      this.hudStatus = hudEls.status;

      this.width = 0;
      this.height = 0;
      this.dpr = 1;
      this.focal = 520;

      // Mouse parallax camera state
      this.mouseTargetX = 0;
      this.mouseTargetY = 0;
      this.camX = 0;
      this.camY = 0;
      this.camRoll = 0;

      // Seamless 18s loop timing
      this.cycleDuration = 18.0;
      this.elapsed = 0;
      this.lastTime = 0;
      this.lastHudUpdate = 0;
      this.rafId = null;
      this.isVisible = true;

      // Pools
      this.wave1Boxes = [];
      this.wave2Boxes = [];
      this.wave2Edges = [];
      this.mistPuffs = [];
      this.motes = [];

      this.initPools();
      this.resize();
      this.bindEvents();
    }

    rand(min, max) {
      return min + Math.random() * (max - min);
    }

    createParamBox(index, isWave2) {
      const labels = ['W', 'LR', 'BIAS', 'ACT', 'GRAD', 'LOSS'];
      const acts = ['ReLU', 'GELU', 'TANH', 'SIGM'];
      const spreadX = isWave2 ? 960 : 1080;
      const spreadY = isWave2 ? 640 : 700;

      // Ensure boxes orbit around the center tunnel without clustering only dead-center
      const angle = (index / (isWave2 ? 52 : 38)) * Math.PI * 2 + this.rand(-0.35, 0.35);
      const radiusFactor = this.rand(0.18, 1.0);
      const x = Math.cos(angle) * spreadX * radiusFactor + this.rand(-110, 110);
      const y = Math.sin(angle) * spreadY * radiusFactor + this.rand(-90, 90);

      // Wave 1 spans t=0..7.8s; Wave 2 spans t=8.6..17.6s
      const startZ = isWave2
        ? this.rand(1250, 2750)
        : this.rand(900, 2250);

      return {
        id: index,
        baseX: x,
        baseY: y,
        startZ,
        z: startZ,
        size: isWave2 ? this.rand(105, 165) : this.rand(118, 192),
        depth: isWave2 ? this.rand(22, 46) : this.rand(26, 54),
        speed: isWave2 ? this.rand(255, 345) : this.rand(245, 325),
        w: this.rand(0.12, 0.98),
        lr: [0.001, 0.003, 0.0005, 0.01][index % 4],
        bias: this.rand(-0.49, 0.49),
        act: acts[index % acts.length],
        metricTag: labels[index % labels.length],
        sliderA: this.rand(0.15, 0.85),
        sliderB: this.rand(0.15, 0.85),
        phaseOffset: this.rand(0, Math.PI * 2),
        invertHeader: index % 3 === 0,
        solidBlock: index % 5 === 0,
        barSeeds: [this.rand(0.2, 1), this.rand(0.2, 1), this.rand(0.2, 1), this.rand(0.2, 1), this.rand(0.2, 1)]
      };
    }

    initPools() {
      this.wave1Boxes = [];
      for (let i = 0; i < 38; i++) {
        this.wave1Boxes.push(this.createParamBox(i, false));
      }

      this.wave2Boxes = [];
      for (let i = 0; i < 52; i++) {
        this.wave2Boxes.push(this.createParamBox(i, true));
      }

      // Build sparse 3D synapse links between nearby Wave 2 boxes
      this.wave2Edges = [];
      for (let i = 0; i < this.wave2Boxes.length; i++) {
        const a = this.wave2Boxes[i];
        let links = 0;
        for (let j = i + 1; j < this.wave2Boxes.length; j++) {
          const b = this.wave2Boxes[j];
          const dx = a.baseX - b.baseX;
          const dy = a.baseY - b.baseY;
          const dz = a.startZ - b.startZ;
          const dist = Math.hypot(dx, dy, dz * 0.65);
          if (dist < 470 && links < 2) {
            this.wave2Edges.push({
              a: i,
              b: j,
              pulseOffset: this.rand(0, 1)
            });
            links++;
          }
        }
      }

      // Volumetric monochrome mist clouds
      this.mistPuffs = [];
      for (let i = 0; i < 20; i++) {
        const angle = (i / 20) * Math.PI * 2;
        this.mistPuffs.push({
          angle,
          radiusBase: this.rand(0.05, 0.42),
          sizeBase: this.rand(0.28, 0.62),
          driftSpeed: this.rand(0.4, 1.15),
          shade: i % 3 === 0 ? 234 : i % 3 === 1 ? 155 : 70,
          phase: this.rand(0, Math.PI * 2)
        });
      }

      // Fine drifting depth motes
      this.motes = [];
      for (let i = 0; i < 60; i++) {
        this.motes.push({
          x: this.rand(-950, 950),
          y: this.rand(-600, 600),
          z: this.rand(120, 2100),
          speed: this.rand(160, 420)
        });
      }
    }

    resize() {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      this.width = Math.max(320, rect.width);
      this.height = Math.max(480, rect.height);
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      this.canvas.width = Math.floor(this.width * this.dpr);
      this.canvas.height = Math.floor(this.height * this.dpr);
      this.focal = Math.min(this.width, this.height) * 0.68;
    }

    bindEvents() {
      window.addEventListener('resize', () => this.resize());

      window.addEventListener(
        'mousemove',
        (e) => {
          this.mouseTargetX = (e.clientX / window.innerWidth - 0.5) * 2;
          this.mouseTargetY = (e.clientY / window.innerHeight - 0.5) * 2;
        },
        { passive: true }
      );

      if ('IntersectionObserver' in window) {
        const observer = new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              this.isVisible = entry.isIntersecting;
              if (this.isVisible && !this.rafId && !REDUCED_MOTION) {
                this.lastTime = performance.now();
                this.rafId = requestAnimationFrame((t) => this.tick(t));
              }
            });
          },
          { threshold: 0.05 }
        );
        observer.observe(this.canvas.parentElement);
      }
    }

    project(x, y, z) {
      if (z <= 12) return null;
      const scale = this.focal / z;
      // Subtle camera parallax + tiny roll
      const px = x - this.camX;
      const py = y - this.camY;
      const cosR = Math.cos(this.camRoll);
      const sinR = Math.sin(this.camRoll);
      const rx = px * cosR - py * sinR;
      const ry = px * sinR + py * cosR;

      return {
        sx: this.width * 0.5 + rx * scale,
        sy: this.height * 0.5 + ry * scale,
        scale
      };
    }

    getCycleState(cycleT) {
      // Phase timing inside 18.0s loop:
      // Wave 1: 0.0 -> 8.2s
      // Mist surge: 6.0 -> 10.6s (peaks at 8.3s)
      // Wave 2: 8.2 -> 17.6s
      // Tail mist crossfade: 16.4 -> 18.0s & 0.0 -> 1.2s
      let mistIntensity = 0;
      if (cycleT >= 5.8 && cycleT <= 10.8) {
        const norm = (cycleT - 5.8) / 5.0;
        mistIntensity = Math.sin(norm * Math.PI);
      } else if (cycleT >= 16.3) {
        const norm = (cycleT - 16.3) / 1.7;
        mistIntensity = Math.sin(norm * Math.PI * 0.5) * 0.72;
      } else if (cycleT <= 1.3) {
        const norm = 1 - cycleT / 1.3;
        mistIntensity = Math.sin(norm * Math.PI * 0.5) * 0.72;
      }

      let phaseLabel = 'PHASE: WAVE_01 // PARAM_CUBES';
      if (cycleT >= 6.4 && cycleT < 9.6) {
        phaseLabel = 'PHASE: MIST_SURGE // DEPTH_FOG';
      } else if (cycleT >= 9.6) {
        phaseLabel = 'PHASE: WAVE_02 // SYNAPSE_MESH';
      }

      return { mistIntensity, phaseLabel };
    }

    drawParamBox(box, z, tGlobal, alphaScale) {
      const proj = this.project(box.baseX, box.baseY, z);
      if (!proj) return null;

      const w = box.size * proj.scale;
      const h = box.size * 0.86 * proj.scale;
      const x = proj.sx - w * 0.5;
      const y = proj.sy - h * 0.5;

      // Cull boxes completely outside viewport
      if (x + w < -80 || x > this.width + 80 || y + h < -80 || y > this.height + 80) {
        return { sx: proj.sx, sy: proj.sy, visible: false, alpha: 0 };
      }

      // Depth fade-in + near-plane clipping fade
      const farFade = Math.min(1, Math.max(0, (2400 - z) / 650));
      const nearFade = z < 95 ? Math.max(0.18, (z - 12) / 83) : 1;
      const alpha = Math.min(1, farFade * nearFade * alphaScale);
      if (alpha <= 0.02) return null;

      const ctx = this.ctx;
      ctx.save();

      // 3D Extruded back-frame for brutalist wireframe cube depth
      const backProj = this.project(box.baseX, box.baseY, z + box.depth);
      if (backProj && w > 24) {
        const bw = box.size * backProj.scale;
        const bh = box.size * 0.86 * backProj.scale;
        const bx = backProj.sx - bw * 0.5;
        const by = backProj.sy - bh * 0.5;

        ctx.strokeStyle = `rgba(136, 136, 136, ${(alpha * 0.36).toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, by, bw, bh);

        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(bx, by);
        ctx.moveTo(x + w, y);
        ctx.lineTo(bx + bw, by);
        ctx.moveTo(x, y + h);
        ctx.lineTo(bx, by + bh);
        ctx.moveTo(x + w, y + h);
        ctx.lineTo(bx + bw, by + bh);
        ctx.stroke();
      }

      // Front face background (creates subtle occlusion + mix-blend contrast)
      ctx.fillStyle = `rgba(6, 6, 6, ${(alpha * 0.78).toFixed(3)})`;
      ctx.fillRect(x, y, w, h);

      ctx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.88).toFixed(3)})`;
      ctx.lineWidth = Math.max(1, Math.min(2.2, proj.scale * 1.4));
      ctx.strokeRect(x, y, w, h);

      // Render miniature UI parameter internals once large enough
      if (w >= 46) {
        const pad = Math.max(4, w * 0.07);
        const headerH = Math.max(10, h * 0.17);

        // Header bar (inverted white block on selected cubes for mix-blend-mode punch)
        if (box.invertHeader) {
          ctx.fillStyle = `rgba(255, 255, 255, ${(alpha * 0.92).toFixed(3)})`;
          ctx.fillRect(x, y, w, headerH);
          ctx.fillStyle = `rgba(0, 0, 0, ${alpha.toFixed(3)})`;
        } else {
          ctx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.45).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(x, y + headerH);
          ctx.lineTo(x + w, y + headerH);
          ctx.stroke();
          ctx.fillStyle = `rgba(234, 234, 234, ${alpha.toFixed(3)})`;
        }

        const fontSize = Math.max(7, Math.min(13, Math.floor(w * 0.088)));
        ctx.font = `700 ${fontSize}px "JetBrains Mono", monospace`;
        ctx.textBaseline = 'middle';
        const nodeLabel = `N.${String(box.id + 1).padStart(2, '0')} // ${box.act}`;
        ctx.fillText(nodeLabel, x + pad, y + headerH * 0.52, w - pad * 2);

        // Flickering live numeric readout
        const osc = Math.sin(tGlobal * 3.1 + box.phaseOffset);
        const liveW = (box.w + osc * 0.045).toFixed(3);
        const liveBias = (box.bias + Math.cos(tGlobal * 2.2 + box.phaseOffset) * 0.03).toFixed(2);

        ctx.fillStyle = `rgba(255, 255, 255, ${(alpha * 0.9).toFixed(3)})`;
        ctx.font = `500 ${Math.max(7, fontSize - 1)}px "JetBrains Mono", monospace`;
        const row1Y = y + headerH + pad + fontSize * 0.45;
        ctx.fillText(`W: ${liveW}`, x + pad, row1Y, w - pad * 2);

        if (w >= 72) {
          const row2Y = row1Y + fontSize * 1.25;
          ctx.fillStyle = `rgba(170, 170, 170, ${(alpha * 0.85).toFixed(3)})`;
          ctx.fillText(`BIAS: ${liveBias}  LR: ${box.lr}`, x + pad, row2Y, w - pad * 2);
        }

        // Micro-sliders
        if (w >= 64) {
          const sliderTop = y + h * 0.56;
          const sliderW = w - pad * 2;
          const knobSize = Math.max(3, w * 0.045);

          const s1 = 0.5 + 0.38 * Math.sin(tGlobal * 1.7 + box.phaseOffset);
          const s2 = 0.5 + 0.38 * Math.cos(tGlobal * 1.3 + box.phaseOffset * 1.4);

          ctx.strokeStyle = `rgba(136, 136, 136, ${(alpha * 0.7).toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x + pad, sliderTop);
          ctx.lineTo(x + pad + sliderW, sliderTop);
          ctx.moveTo(x + pad, sliderTop + knobSize * 2.4);
          ctx.lineTo(x + pad + sliderW, sliderTop + knobSize * 2.4);
          ctx.stroke();

          ctx.fillStyle = `rgba(255, 255, 255, ${alpha.toFixed(3)})`;
          ctx.fillRect(
            x + pad + sliderW * s1 - knobSize * 0.5,
            sliderTop - knobSize * 0.5,
            knobSize,
            knobSize
          );
          ctx.fillRect(
            x + pad + sliderW * s2 - knobSize * 0.5,
            sliderTop + knobSize * 2.4 - knobSize * 0.5,
            knobSize,
            knobSize
          );
        }

        // Bottom weight histogram bars or solid highlight block
        if (w >= 86) {
          const barBaseY = y + h - pad;
          const barMaxH = h * 0.16;
          const barW = (w - pad * 2) / 5 - 2;
          for (let b = 0; b < 5; b++) {
            const val = 0.25 + 0.75 * Math.abs(Math.sin(tGlobal * 2.0 + b * 0.9 + box.phaseOffset));
            const bh = barMaxH * val * box.barSeeds[b];
            ctx.fillStyle =
              box.solidBlock && b % 2 === 0
                ? `rgba(255, 255, 255, ${(alpha * 0.9).toFixed(3)})`
                : `rgba(180, 180, 180, ${(alpha * 0.65).toFixed(3)})`;
            ctx.fillRect(x + pad + b * (barW + 2), barBaseY - bh, Math.max(2, barW), bh);
          }
        }
      }

      ctx.restore();
      return { sx: proj.sx, sy: proj.sy, visible: true, alpha };
    }

    drawVolumetricMist(intensity, tGlobal) {
      if (intensity <= 0.01) return;
      const ctx = this.ctx;
      const cx = this.width * 0.5 - this.camX * 0.22;
      const cy = this.height * 0.5 - this.camY * 0.22;
      const maxDim = Math.max(this.width, this.height);

      ctx.save();

      // Core central depth bloom from which Wave 2 emerges
      const coreRadius = maxDim * (0.34 + intensity * 0.42);
      const coreGrad = ctx.createRadialGradient(cx, cy, 4, cx, cy, coreRadius);
      coreGrad.addColorStop(0, `rgba(234, 234, 234, ${(intensity * 0.44).toFixed(3)})`);
      coreGrad.addColorStop(0.32, `rgba(136, 136, 136, ${(intensity * 0.25).toFixed(3)})`);
      coreGrad.addColorStop(0.7, `rgba(17, 17, 17, ${(intensity * 0.16).toFixed(3)})`);
      coreGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      ctx.fillStyle = coreGrad;
      ctx.fillRect(0, 0, this.width, this.height);

      // Layered drifting monochrome mist clouds
      for (let i = 0; i < this.mistPuffs.length; i++) {
        const p = this.mistPuffs[i];
        const driftAngle = p.angle + Math.sin(tGlobal * 0.45 + p.phase) * 0.22;
        const radialExpand = (p.radiusBase + intensity * 0.18) * maxDim * 0.62;
        const px = cx + Math.cos(driftAngle) * radialExpand;
        const py = cy + Math.sin(driftAngle) * radialExpand * 0.72;
        const pr = maxDim * p.sizeBase * (0.45 + intensity * 0.55);

        const grad = ctx.createRadialGradient(px, py, 0, px, py, pr);
        const peakAlpha = intensity * (p.shade > 200 ? 0.16 : 0.22);
        grad.addColorStop(0, `rgba(${p.shade}, ${p.shade}, ${p.shade}, ${peakAlpha.toFixed(3)})`);
        grad.addColorStop(0.55, `rgba(${p.shade}, ${p.shade}, ${p.shade}, ${(peakAlpha * 0.35).toFixed(3)})`);
        grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, pr, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();
    }

    drawGridPerspective() {
      const ctx = this.ctx;
      const cx = this.width * 0.5 - this.camX * 0.15;
      const cy = this.height * 0.5 - this.camY * 0.15;

      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
      ctx.lineWidth = 1;

      // Subtle perspective vanishing rays
      const corners = [
        [0, 0],
        [this.width, 0],
        [this.width, this.height],
        [0, this.height],
        [this.width * 0.5, 0],
        [this.width * 0.5, this.height],
        [0, this.height * 0.5],
        [this.width, this.height * 0.5]
      ];
      ctx.beginPath();
      for (let i = 0; i < corners.length; i++) {
        ctx.moveTo(cx, cy);
        ctx.lineTo(corners[i][0], corners[i][1]);
      }
      ctx.stroke();

      // Depth guide frames
      const rings = [0.16, 0.34, 0.58];
      for (let i = 0; i < rings.length; i++) {
        const rw = this.width * rings[i];
        const rh = this.height * rings[i];
        ctx.strokeRect(cx - rw * 0.5, cy - rh * 0.5, rw, rh);
      }
      ctx.restore();
    }

    renderFrame(tGlobal) {
      const ctx = this.ctx;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

      // Pure black canvas wipe
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, this.width, this.height);

      // Lerp mouse parallax camera
      const targetCamX = this.mouseTargetX * 150;
      const targetCamY = this.mouseTargetY * 95;
      const targetRoll = this.mouseTargetX * 0.032;
      this.camX += (targetCamX - this.camX) * 0.065;
      this.camY += (targetCamY - this.camY) * 0.065;
      this.camRoll += (targetRoll - this.camRoll) * 0.065;

      this.drawGridPerspective();

      const cycleT = tGlobal % this.cycleDuration;
      const { mistIntensity, phaseLabel } = this.getCycleState(cycleT);

      // Drifting monochrome depth motes
      ctx.fillStyle = 'rgba(255, 255, 255, 0.32)';
      for (let i = 0; i < this.motes.length; i++) {
        const m = this.motes[i];
        const mz = ((m.z - tGlobal * m.speed) % 2100 + 2100) % 2100 + 40;
        const p = this.project(m.x, m.y, mz);
        if (p) {
          const s = Math.max(1, 2.4 * p.scale);
          ctx.fillRect(p.sx, p.sy, s, s);
        }
      }

      // WAVE 1: active 0.0s .. 8.3s (also subtly pre-warms at cycle end)
      if (cycleT <= 8.4) {
        const w1Boxes = [];
        for (let i = 0; i < this.wave1Boxes.length; i++) {
          const b = this.wave1Boxes[i];
          const z = b.startZ - cycleT * b.speed;
          if (z > 14 && z < 2450) {
            w1Boxes.push({ box: b, z });
          }
        }
        // Painter's sort back-to-front
        w1Boxes.sort((a, b) => b.z - a.z);
        for (let i = 0; i < w1Boxes.length; i++) {
          this.drawParamBox(w1Boxes[i].box, w1Boxes[i].z, tGlobal, 1.0);
        }
      }

      // VOLUMETRIC MIST TRANSITION LAYER
      this.drawVolumetricMist(mistIntensity, tGlobal);

      // WAVE 2: emerges out of the mist from depth (7.6s .. 18.0s)
      if (cycleT >= 7.5) {
        const w2Elapsed = cycleT - 7.5;
        const w2Positions = new Array(this.wave2Boxes.length);
        const w2RenderList = [];

        for (let i = 0; i < this.wave2Boxes.length; i++) {
          const b = this.wave2Boxes[i];
          const z = b.startZ - w2Elapsed * b.speed;
          if (z > 14 && z < 2650) {
            const p = this.project(b.baseX, b.baseY, z);
            w2Positions[i] = p ? { sx: p.sx, sy: p.sy, z } : null;
            w2RenderList.push({ box: b, z, idx: i });
          } else {
            w2Positions[i] = null;
          }
        }

        // Draw interconnected 3D synapse mesh behind Wave 2 squares
        ctx.save();
        for (let e = 0; e < this.wave2Edges.length; e++) {
          const edge = this.wave2Edges[e];
          const pa = w2Positions[edge.a];
          const pb = w2Positions[edge.b];
          if (!pa || !pb) continue;
          const avgZ = (pa.z + pb.z) * 0.5;
          const edgeAlpha = Math.min(0.45, Math.max(0.05, (2500 - avgZ) / 2200));

          ctx.strokeStyle = `rgba(255, 255, 255, ${edgeAlpha.toFixed(3)})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(pa.sx, pa.sy);
          ctx.lineTo(pb.sx, pb.sy);
          ctx.stroke();

          // Signal pulse dot traveling along the 3D edge
          const pulseT = (tGlobal * 0.85 + edge.pulseOffset) % 1;
          const dotX = pa.sx + (pb.sx - pa.sx) * pulseT;
          const dotY = pa.sy + (pb.sy - pa.sy) * pulseT;
          ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(1, edgeAlpha * 2.2).toFixed(3)})`;
          ctx.fillRect(dotX - 1.5, dotY - 1.5, 3, 3);
        }
        ctx.restore();

        // Draw Wave 2 parameter squares back-to-front
        w2RenderList.sort((a, b) => b.z - a.z);
        for (let i = 0; i < w2RenderList.length; i++) {
          const item = w2RenderList[i];
          const emergeAlpha = Math.min(1, w2Elapsed / 1.4);
          this.drawParamBox(item.box, item.z, tGlobal, emergeAlpha);
        }
      }

      // Throttled HUD telemetry update (~10 Hz)
      if (tGlobal - this.lastHudUpdate > 0.1) {
        this.lastHudUpdate = tGlobal;
        if (this.hudPhase && this.hudPhase.textContent !== phaseLabel) {
          this.hudPhase.textContent = phaseLabel;
        }
        if (this.hudCam) {
          const cxVal = Math.abs(this.camX / 150) < 0.005 ? 0 : this.camX / 150;
          const cyVal = Math.abs(this.camY / 95) < 0.005 ? 0 : this.camY / 95;
          const cxStr = `${cxVal >= 0 ? '+' : ''}${cxVal.toFixed(2)}`;
          const cyStr = `${cyVal >= 0 ? '+' : ''}${cyVal.toFixed(2)}`;
          this.hudCam.textContent = `CAM: [${cxStr}, ${cyStr}]`;
        }
      }
    }

    tick(now) {
      if (!this.isVisible || REDUCED_MOTION) {
        this.rafId = null;
        return;
      }
      const dt = Math.min(0.05, (now - this.lastTime) / 1000);
      this.lastTime = now;
      this.elapsed += dt;

      this.renderFrame(this.elapsed);
      this.rafId = requestAnimationFrame((t) => this.tick(t));
    }

    start() {
      if (REDUCED_MOTION) {
        this.renderFrame(2.4);
        if (this.hudStatus) this.hudStatus.textContent = 'STATUS: REDUCED_MOTION';
        return;
      }
      this.lastTime = performance.now();
      this.rafId = requestAnimationFrame((t) => this.tick(t));
    }
  }

  /* ========================================================================
     4. BUTTER-SMOOTH INERTIAL SCROLL & TELEMETRY
     ======================================================================== */
  function initSmoothScroll() {
    const coordsEl = document.getElementById('scroll-coords');
    const navLinks = Array.from(document.querySelectorAll('.topbar-nav .nav-link'));
    const sections = ['hero', 'wiki', 'models', 'studio']
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    const updateTelemetry = () => {
      const y = Math.round(window.scrollY);
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const pct = Math.min(100, Math.max(0, Math.round((y / maxScroll) * 100)));
      if (coordsEl) {
        coordsEl.textContent = `Y: ${String(y).padStart(4, '0')}PX // ${String(pct).padStart(2, '0')}%`;
      }

      const probeY = y + window.innerHeight * 0.35;
      let activeId = 'hero';
      for (let i = 0; i < sections.length; i++) {
        if (probeY >= sections[i].offsetTop) {
          activeId = sections[i].id;
        }
      }
      navLinks.forEach((link) => {
        const target = link.getAttribute('data-scroll-target');
        link.classList.toggle('is-active', target === `#${activeId}`);
      });
    };

    window.addEventListener('scroll', updateTelemetry, { passive: true });
    updateTelemetry();

    const isCoarsePointer = window.matchMedia('(pointer: coarse)').matches;
    if (REDUCED_MOTION || isCoarsePointer) {
      return;
    }

    document.documentElement.classList.add('js-smooth-scroll');

    let currentY = window.scrollY;
    let targetY = window.scrollY;
    let isAnimating = false;
    let rafId = null;

    const getMaxScroll = () =>
      Math.max(0, document.documentElement.scrollHeight - window.innerHeight);

    const step = () => {
      const diff = targetY - currentY;
      if (Math.abs(diff) < 0.35) {
        currentY = targetY;
        window.scrollTo(0, Math.round(currentY));
        isAnimating = false;
        rafId = null;
        return;
      }

      currentY += diff * 0.1;
      isAnimating = true;
      window.scrollTo(0, currentY);
      rafId = requestAnimationFrame(step);
    };

    const kick = () => {
      if (!rafId) {
        isAnimating = true;
        rafId = requestAnimationFrame(step);
      }
    };

    window.addEventListener(
      'wheel',
      (e) => {
        if (e.ctrlKey) return;
        e.preventDefault();

        let delta = e.deltaY;
        if (e.deltaMode === 1) delta *= 36;
        else if (e.deltaMode === 2) delta *= window.innerHeight * 0.85;

        targetY = Math.min(getMaxScroll(), Math.max(0, targetY + delta));
        kick();
      },
      { passive: false }
    );

    window.addEventListener(
      'scroll',
      () => {
        if (!isAnimating) {
          currentY = window.scrollY;
          targetY = window.scrollY;
        }
      },
      { passive: true }
    );

    window.addEventListener('resize', () => {
      targetY = Math.min(getMaxScroll(), targetY);
      currentY = Math.min(getMaxScroll(), currentY);
    });

    // Smooth anchor navigation
    document.querySelectorAll('[data-scroll-target]').forEach((el) => {
      el.addEventListener('click', (e) => {
        const selector = el.getAttribute('data-scroll-target');
        const targetEl = selector ? document.querySelector(selector) : null;
        if (!targetEl) return;
        e.preventDefault();
        const headerOffset = selector === '#hero' ? 0 : 52;
        targetY = Math.min(
          getMaxScroll(),
          Math.max(0, targetEl.getBoundingClientRect().top + window.scrollY - headerOffset)
        );
        kick();
      });
    });
  }

  /* ========================================================================
     5. INTERSECTION OBSERVER STAGGERED REVEAL
     ======================================================================== */
  function initScrollReveals() {
    const items = document.querySelectorAll('.reveal');
    if (!('IntersectionObserver' in window) || REDUCED_MOTION) {
      items.forEach((el) => el.classList.add('is-visible'));
      return;
    }

    const observer = new IntersectionObserver(
      (entries, obs) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.1, rootMargin: '0px 0px -30px 0px' }
    );

    items.forEach((el) => observer.observe(el));
  }

  /* ========================================================================
     6. MINI WIKI INTERACTIVE TERMINOLOGY MATRIX
     ======================================================================== */
  function getTermSchematicSVG(type) {
    switch (type) {
      case 'neuron':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <line x1="28" y1="18" x2="145" y2="46" stroke="#555" stroke-width="1.2"/>
            <line x1="28" y1="46" x2="145" y2="46" stroke="#fff" stroke-width="1.4"/>
            <line x1="28" y1="74" x2="145" y2="46" stroke="#555" stroke-width="1.2"/>
            <line x1="175" y1="46" x2="290" y2="46" stroke="#fff" stroke-width="1.6"/>
            <circle cx="28" cy="18" r="5" fill="#000" stroke="#888" stroke-width="1.3"/>
            <circle cx="28" cy="46" r="5" fill="#000" stroke="#fff" stroke-width="1.3"/>
            <circle cx="28" cy="74" r="5" fill="#000" stroke="#888" stroke-width="1.3"/>
            <circle cx="160" cy="46" r="16" fill="#000" stroke="#fff" stroke-width="1.6"/>
            <text x="160" y="50" fill="#fff" font-size="11" font-family="JetBrains Mono, monospace" text-anchor="middle">Σ+f</text>
            <rect x="278" y="38" width="16" height="16" fill="#fff"/>
            <text x="286" y="50" fill="#000" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace" text-anchor="middle">y</text>
          </svg>`;
      case 'weights':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <rect x="24" y="16" width="76" height="60" fill="#000" stroke="#888"/>
            <text x="62" y="42" fill="#888" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="middle">WEIGHT MATRIX</text>
            <text x="62" y="57" fill="#fff" font-size="11" font-family="JetBrains Mono, monospace" text-anchor="middle">[0.74, -0.18]</text>
            <line x1="100" y1="46" x2="145" y2="46" stroke="#fff" stroke-width="1.5"/>
            <rect x="145" y="28" width="36" height="36" fill="#fff"/>
            <text x="163" y="50" fill="#000" font-size="12" font-weight="700" font-family="JetBrains Mono, monospace" text-anchor="middle">+ b</text>
            <line x1="181" y1="46" x2="226" y2="46" stroke="#fff" stroke-width="1.5"/>
            <rect x="226" y="20" width="70" height="52" fill="#000" stroke="#fff"/>
            <text x="261" y="49" fill="#fff" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">LOGIT z</text>
          </svg>`;
      case 'activation':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <line x1="20" y1="68" x2="145" y2="68" stroke="#444" stroke-width="1"/>
            <line x1="75" y1="14" x2="75" y2="80" stroke="#444" stroke-width="1"/>
            <polyline points="24,68 75,68 136,18" fill="none" stroke="#fff" stroke-width="2"/>
            <text x="82" y="22" fill="#888" font-size="9" font-family="JetBrains Mono, monospace">ReLU</text>
            <line x1="175" y1="68" x2="300" y2="68" stroke="#444" stroke-width="1"/>
            <line x1="237" y1="14" x2="237" y2="80" stroke="#444" stroke-width="1"/>
            <path d="M 180 66 C 222 66, 252 18, 296 18" fill="none" stroke="#fff" stroke-width="2"/>
            <text x="245" y="79" fill="#888" font-size="9" font-family="JetBrains Mono, monospace">SIGMOID</text>
          </svg>`;
      case 'epoch':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <line x1="28" y1="74" x2="296" y2="74" stroke="#444"/>
            <line x1="28" y1="14" x2="28" y2="74" stroke="#444"/>
            <path d="M 32 18 Q 92 64, 290 68" fill="none" stroke="#fff" stroke-width="2"/>
            <circle cx="58" cy="37" r="3.5" fill="#fff"/>
            <circle cx="115" cy="56" r="3.5" fill="#fff"/>
            <circle cx="210" cy="65" r="3.5" fill="#fff"/>
            <text x="290" y="24" fill="#888" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="end">LOSS ↓ ACROSS EPOCHS</text>
          </svg>`;
      case 'cnn':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <rect x="24" y="16" width="56" height="56" fill="#000" stroke="#666"/>
            <rect x="34" y="26" width="22" height="22" fill="none" stroke="#fff" stroke-width="1.6"/>
            <line x1="56" y1="26" x2="145" y2="38" stroke="#fff" stroke-width="1.2"/>
            <line x1="56" y1="48" x2="145" y2="38" stroke="#fff" stroke-width="1.2"/>
            <rect x="145" y="22" width="42" height="42" fill="#000" stroke="#fff"/>
            <rect x="155" y="32" width="14" height="14" fill="#fff"/>
            <line x1="187" y1="43" x2="236" y2="43" stroke="#888" stroke-width="1.4"/>
            <rect x="236" y="28" width="58" height="30" fill="#000" stroke="#fff"/>
            <text x="265" y="47" fill="#fff" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="middle">LOGITS</text>
          </svg>`;
      case 'nlp':
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <rect x="20" y="20" width="48" height="22" fill="#000" stroke="#fff"/>
            <text x="44" y="34" fill="#fff" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="middle">TOK_1</text>
            <rect x="20" y="52" width="48" height="22" fill="#000" stroke="#888"/>
            <text x="44" y="66" fill="#888" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="middle">TOK_2</text>
            <path d="M 68 31 C 110 18, 130 74, 165 46" fill="none" stroke="#fff" stroke-width="1.4"/>
            <path d="M 68 63 C 110 74, 130 18, 165 46" fill="none" stroke="#888" stroke-width="1.2"/>
            <rect x="165" y="24" width="66" height="44" fill="#fff"/>
            <text x="198" y="49" fill="#000" font-size="9" font-weight="700" font-family="JetBrains Mono, monospace" text-anchor="middle">SELF-ATTN</text>
            <line x1="231" y1="46" x2="262" y2="46" stroke="#fff" stroke-width="1.5"/>
            <rect x="262" y="30" width="38" height="32" fill="#000" stroke="#fff"/>
            <text x="281" y="49" fill="#fff" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="middle">CLS</text>
          </svg>`;
      case 'rl':
      default:
        return `
          <svg viewBox="0 0 320 92" aria-hidden="true">
            <rect x="24" y="26" width="84" height="40" fill="#fff"/>
            <text x="66" y="49" fill="#000" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace" text-anchor="middle">AGENT π(a|s)</text>
            <rect x="212" y="26" width="84" height="40" fill="#000" stroke="#fff" stroke-width="1.5"/>
            <text x="254" y="49" fill="#fff" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle">PHYSICS ENV</text>
            <path d="M 108 34 L 212 34" stroke="#fff" stroke-width="1.4"/>
            <text x="160" y="27" fill="#fff" font-size="8" font-family="JetBrains Mono, monospace" text-anchor="middle">ACTION aₜ</text>
            <path d="M 212 58 L 108 58" stroke="#888" stroke-width="1.4" stroke-dasharray="4 3"/>
            <text x="160" y="72" fill="#888" font-size="8" font-family="JetBrains Mono, monospace" text-anchor="middle">STATE sₜ₊₁ + REWARD rₜ</text>
          </svg>`;
    }
  }

  function initWikiMatrix() {
    const listEl = document.getElementById('wiki-term-list');
    const inspectorEl = document.getElementById('wiki-inspector');
    if (!listEl || !inspectorEl) return;

    let lockedIndex = 0;

    const renderInspector = (idx, animate = true) => {
      const item = WIKI_TERMS[idx];
      if (!item) return;

      inspectorEl.innerHTML = `
        <div class="${animate ? 'inspector-animate' : ''}">
          <div class="inspector-header">
            <span class="coord-tag">[TERM.${item.index}] // ${item.shortTag}</span>
            <span class="coord-tag muted">ACTIVE_SPEC</span>
          </div>
          <h3 class="inspector-title" style="margin-top: 16px;">${item.term}</h3>
          <p class="inspector-summary" style="margin-top: 10px;">${item.summary}</p>

          <div class="inspector-schematic" style="margin-top: 18px;">
            <span class="inspector-block-label">TOPOLOGY SCHEMATIC</span>
            ${getTermSchematicSVG(item.diagramType)}
          </div>

          <div class="inspector-blocks" style="margin-top: 14px;">
            <div class="inspector-block">
              <span class="inspector-block-label">CANONICAL FORMULA</span>
              <code class="inspector-formula">${item.formula}</code>
            </div>
            <div class="inspector-block">
              <span class="inspector-block-label">MATHEMATICAL ROLE</span>
              <p class="inspector-block-value">${item.mathRole}</p>
            </div>
            <div class="inspector-block">
              <span class="inspector-block-label">REAL-WORLD USE CASE</span>
              <p class="inspector-block-value">${item.useCase}</p>
            </div>
          </div>
        </div>
      `;
    };

    const setActiveTerm = (idx, toggleMobileExpand = false) => {
      lockedIndex = idx;
      const rows = listEl.querySelectorAll('.term-item');
      rows.forEach((row, i) => {
        const isTarget = i === idx;
        row.classList.toggle('is-active', isTarget);
        const btn = row.querySelector('.term-trigger');
        if (toggleMobileExpand) {
          const shouldExpand = isTarget ? !row.classList.contains('is-expanded') : false;
          row.classList.toggle('is-expanded', shouldExpand);
          if (btn) btn.setAttribute('aria-expanded', String(shouldExpand));
        }
      });
      renderInspector(idx, true);
    };

    listEl.innerHTML = WIKI_TERMS.map(
      (item, idx) => `
      <div class="term-item ${idx === 0 ? 'is-active is-expanded' : ''}" data-term-index="${idx}">
        <button
          type="button"
          class="term-trigger"
          aria-expanded="${idx === 0 ? 'true' : 'false'}"
          aria-controls="term-panel-${idx}"
        >
          <span class="term-left">
            <span class="term-idx">[${item.index}]</span>
            <span class="term-name">${item.term}</span>
          </span>
          <span class="term-right">
            <span class="term-tag">${item.shortTag}</span>
            <span class="term-chevron" aria-hidden="true">+</span>
          </span>
        </button>
        <div id="term-panel-${idx}" class="term-inline-panel">
          <div class="inline-panel-grid">
            <p class="inspector-summary">${item.summary}</p>
            <div class="inspector-block">
              <span class="inspector-block-label">FORMULA</span>
              <code class="inspector-formula">${item.formula}</code>
            </div>
            <div class="inspector-block">
              <span class="inspector-block-label">MATHEMATICAL ROLE</span>
              <p class="inspector-block-value">${item.mathRole}</p>
            </div>
            <div class="inspector-block">
              <span class="inspector-block-label">USE CASE</span>
              <p class="inspector-block-value">${item.useCase}</p>
            </div>
          </div>
        </div>
      </div>
    `
    ).join('');

    renderInspector(0, false);

    listEl.querySelectorAll('.term-item').forEach((row, idx) => {
      const btn = row.querySelector('.term-trigger');
      if (!btn) return;

      btn.addEventListener('mouseenter', () => {
        if (window.innerWidth > 960) {
          renderInspector(idx, true);
          listEl.querySelectorAll('.term-item').forEach((r, i) => {
            r.classList.toggle('is-active', i === idx);
          });
        }
      });

      btn.addEventListener('click', () => {
        setActiveTerm(idx, true);
      });
    });

    listEl.addEventListener('mouseleave', () => {
      if (window.innerWidth > 960) {
        listEl.querySelectorAll('.term-item').forEach((r, i) => {
          r.classList.toggle('is-active', i === lockedIndex);
        });
        renderInspector(lockedIndex, false);
      }
    });
  }

  /* ========================================================================
     7. PROCEDURAL SVG NEURAL NETWORK TOPOLOGY GENERATOR
     ======================================================================== */
  function buildNetworkSVG(model) {
    const graph = model.networkGraph || {
      type: 'mlp',
      layers: [
        { label: 'IN', nodes: 4, shape: 'circle' },
        { label: 'H1', nodes: 6, shape: 'circle' },
        { label: 'H2', nodes: 5, shape: 'circle' },
        { label: 'OUT', nodes: 2, shape: 'circle' }
      ]
    };

    const layers = graph.layers;
    const width = 360;
    const height = 136;
    const padX = 38;
    const usableW = width - padX * 2;
    const topPad = 14;
    const bottomPad = 24;
    const usableH = height - topPad - bottomPad;

    const coords = layers.map((layer, li) => {
      const x = layers.length === 1 ? width * 0.5 : padX + (li / (layers.length - 1)) * usableW;
      const count = Math.max(1, Math.min(7, layer.nodes));
      const nodes = [];
      for (let ni = 0; ni < count; ni++) {
        const y =
          count === 1
            ? topPad + usableH * 0.5
            : topPad + ((ni + 0.5) / count) * usableH;
        nodes.push({ x, y, shape: layer.shape || 'circle' });
      }
      return { label: layer.label, x, nodes };
    });

    const baseLines = [];
    const pulseLines = [];

    for (let li = 0; li < coords.length - 1; li++) {
      const curr = coords[li];
      const next = coords[li + 1];
      const delayMs = li * 260;

      for (let i = 0; i < curr.nodes.length; i++) {
        const a = curr.nodes[i];
        for (let j = 0; j < next.nodes.length; j++) {
          const b = next.nodes[j];
          // For convolutional/square feature layers, use local receptive field connections
          if (a.shape === 'square' && b.shape === 'square') {
            const normA = i / Math.max(1, curr.nodes.length - 1);
            const normB = j / Math.max(1, next.nodes.length - 1);
            if (Math.abs(normA - normB) > 0.42) continue;
          }

          baseLines.push(
            `<line class="synapse-base" x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" />`
          );

          // Highlight a deterministic subset of synapses for crisp signal pulse animation
          if ((i + j + li) % 3 === 0) {
            pulseLines.push(
              `<line class="synapse-pulse" pathLength="100" style="--pulse-delay: ${delayMs}ms;" x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" />`
            );
          }
        }
      }
    }

    const nodeShapes = [];
    const labels = [];

    coords.forEach((layer, li) => {
      const nodeDelay = li * 260;
      layer.nodes.forEach((n, ni) => {
        const pulseCls = (ni + li) % 2 === 0 ? 'nn-node nn-node-pulse' : 'nn-node';
        if (n.shape === 'square') {
          const sz = 9;
          nodeShapes.push(
            `<rect class="${pulseCls}" style="--node-delay: ${nodeDelay}ms;" x="${(n.x - sz * 0.5).toFixed(1)}" y="${(n.y - sz * 0.5).toFixed(1)}" width="${sz}" height="${sz}" />`
          );
        } else {
          nodeShapes.push(
            `<circle class="${pulseCls}" style="--node-delay: ${nodeDelay}ms;" cx="${n.x.toFixed(1)}" cy="${n.y.toFixed(1)}" r="4.8" />`
          );
        }
      });

      labels.push(
        `<text class="nn-layer-label" x="${layer.x.toFixed(1)}" y="${height - 5}">${layer.label}</text>`
      );
    });

    return `
      <svg class="network-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${model.name} neural network topology diagram">
        ${baseLines.join('')}
        ${pulseLines.join('')}
        ${nodeShapes.join('')}
        ${labels.join('')}
      </svg>
    `;
  }

  /* ========================================================================
     8. 10-MODEL DECK, CATEGORY FILTERS & GITHUB DOWNLOAD HUB
     ======================================================================== */
  function showToast(message) {
    const toast = document.getElementById('status-toast');
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add('is-visible');
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      toast.classList.remove('is-visible');
    }, 3600);
  }

  function triggerProgrammaticDownload(url, filename) {
    const link = document.createElement('a');
    link.href = url;
    link.download = filename || '';
    link.rel = 'noopener';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  async function handleModelDownload(btn, model) {
    const labelEl = btn.querySelector('.btn-label');
    if (!labelEl || btn.classList.contains('is-fetching')) return;

    btn.classList.remove('is-done', 'is-pending');
    btn.classList.add('is-fetching');
    labelEl.textContent = 'FETCHING_WEIGHTS...';

    const minAnimPromise = new Promise((resolve) => setTimeout(resolve, 540));
    const url = model.downloadUrl || `./models/${model.filename}`;
    const isHttp = window.location.protocol === 'http:' || window.location.protocol === 'https:';
    const isLocalRelative = url.startsWith('./') || url.startsWith('/') || !url.includes('://');

    let fileExists = true;
    if (isHttp && isLocalRelative) {
      try {
        const headRes = await fetch(url, { method: 'HEAD' });
        fileExists = headRes.ok;
      } catch {
        fileExists = false;
      }
    }

    await minAnimPromise;
    btn.classList.remove('is-fetching');

    if (fileExists) {
      triggerProgrammaticDownload(url, model.filename);
      btn.classList.add('is-done');
      labelEl.textContent = '[ DOWNLOAD_READY ✓ ]';
      showToast(`WEIGHTS DISPATCHED: ${model.filename} (${model.size})`);
    } else {
      btn.classList.add('is-pending');
      labelEl.textContent = '[ WEIGHTS_PENDING // /MODELS/ ]';
      showToast(`PLACE "${model.filename}" IN /models/ OR SET GITHUB RELEASE URL IN models.json`);
    }

    setTimeout(() => {
      btn.classList.remove('is-done', 'is-pending');
      labelEl.textContent = '[ DOWNLOAD MODEL ↓ ]';
    }, 2600);
  }

  async function initModelHub() {
    const gridEl = document.getElementById('model-grid');
    const countBadgeEl = document.getElementById('models-count-badge');
    const filterTabs = Array.from(document.querySelectorAll('.filter-tab'));
    if (!gridEl) return;

    let manifest = FALLBACK_MANIFEST;
    try {
      const res = await fetch('./models.json', { cache: 'no-store' });
      if (res.ok) {
        const parsed = await res.json();
        if (parsed && Array.isArray(parsed.models) && parsed.models.length > 0) {
          manifest = parsed;
        }
      }
    } catch {
      // Fallback inline manifest automatically used when opened via file://
    }

    if (manifest.repository) {
      const topRepo = document.getElementById('topbar-repo-link');
      const footerRepo = document.getElementById('footer-repo-link');
      if (topRepo) topRepo.href = manifest.repository;
      if (footerRepo) footerRepo.href = manifest.repository;
    }

    const models = manifest.models;
    let activeFilter = 'ALL';

    filterTabs.forEach((tab) => {
      const cat = tab.getAttribute('data-filter') || 'ALL';
      const cnt = cat === 'ALL' ? models.length : models.filter((m) => m.category === cat).length;
      tab.textContent = `${cat} [${cnt}]`;
    });

    const renderCards = (category) => {
      const filtered =
        category === 'ALL' ? models : models.filter((m) => m.category === category);

      if (countBadgeEl) {
        countBadgeEl.textContent = `REPO./MODELS/ [${String(filtered.length).padStart(2, '0')}]`;
      }

      gridEl.innerHTML = '';
      filtered.forEach((model, idx) => {
        const card = document.createElement('article');
        card.className = 'model-card';
        card.style.animationDelay = `${idx * 40}ms`;
        card.setAttribute('data-category', model.category);

        const trainedBadge = model.trained ? '<span class="trained-badge">PRE-TRAINED</span>' : '';

        card.innerHTML = `
          <div class="model-card-top">
            <span class="coord-tag">[${model.id}]</span>
            <div class="model-badges">
              ${trainedBadge}
              <span class="domain-badge">${model.category}</span>
              <span class="format-badge">${model.format} &bull; ${model.size}</span>
            </div>
          </div>

          <div class="model-title-row">
            <h3 class="model-name">${model.name}</h3>
            <span class="model-arch">${model.architecture} &bull; ${model.params} PARAMS</span>
          </div>

          <p class="model-summary">${model.summary}</p>

          <div class="model-graph-box">
            <div class="graph-box-header">
              <span>TOPOLOGY_GRAPH</span>
              <span>HOVER TO PULSE SYNAPSES</span>
            </div>
            ${buildNetworkSVG(model)}
          </div>

          <div class="model-specs">
            <div class="spec-cell">
              <span class="spec-cell-k">INPUT TENSOR</span>
              <span class="spec-cell-v">${model.inputSpec}</span>
            </div>
            <div class="spec-cell">
              <span class="spec-cell-k">OUTPUT HEAD</span>
              <span class="spec-cell-v">${model.outputSpec}</span>
            </div>
          </div>

          <button type="button" class="download-btn" data-model-id="${model.id}">
            <span class="btn-label">[ DOWNLOAD MODEL &darr; ]</span>
          </button>
        `;

        const dlBtn = card.querySelector('.download-btn');
        dlBtn.addEventListener('click', () => handleModelDownload(dlBtn, model));
        gridEl.appendChild(card);
      });
    };

    filterTabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const selected = tab.getAttribute('data-filter') || 'ALL';
        if (selected === activeFilter) return;
        activeFilter = selected;

        filterTabs.forEach((t) => {
          const isMatch = t === tab;
          t.classList.toggle('is-active', isMatch);
          t.setAttribute('aria-selected', String(isMatch));
        });

        renderCards(activeFilter);
      });
    });

    renderCards(activeFilter);
  }

  /* ========================================================================
     9. BOOTSTRAP
     ======================================================================== */
  document.addEventListener('DOMContentLoaded', () => {
    const heroCanvas = document.getElementById('hero-canvas');
    if (heroCanvas) {
      const engine = new HeroTunnelEngine(heroCanvas, {
        phase: document.getElementById('hud-phase'),
        cam: document.getElementById('hud-cam'),
        status: document.getElementById('hud-status')
      });
      engine.start();
    }

    initSmoothScroll();
    initScrollReveals();
    initWikiMatrix();
    initModelHub();

    const exeBtn = document.getElementById('studio-download-exe');
    if (exeBtn) {
      exeBtn.addEventListener('click', () => {
        showToast('DOWNLOADING NN-STUDIO-WIN64.EXE (48.8 MB) FROM GITHUB RELEASES');
      });
    }
    const zipBtn = document.getElementById('studio-download-zip');
    if (zipBtn) {
      zipBtn.addEventListener('click', () => {
        showToast('DOWNLOADING NN-STUDIO-SOURCE.ZIP (3.36 MB) FROM GITHUB RELEASES');
      });
    }
  });
})();
