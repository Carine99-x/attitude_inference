# Inferring Agent Attitudes from Behavioral Signals
### A ROS2-Based Virtual Agent Pipeline for Real-Time Latent State Estimation

> **Research question:** Can an agent's latent attitude remain inferable from non-linguistic behavioral signals alone — when state persistence and internal dynamics introduce temporal dependency and additional uncertainty?

---

## Motivation

I am interested in the internal state behind a behavior — what drives it, not just what it looks like from the outside.

That curiosity led me to this problem: could I infer a hidden attitude from nothing but raw behavioral signals — latency, length, a sentiment score — without ever knowing what was actually said or done? No language, no semantic content, just numbers. That constraint is what makes the problem worth solving.

---

## Overview

This project investigates whether a virtual agent's **latent attitude** (Friendly / Indifferent / Hostile) can be inferred solely from quantitative behavioral signals, without using language content or semantic understanding.

The system is built as a modular **ROS2 pipeline** on Ubuntu 24.04 (WSL2), integrating a PyTorch MLP classifier into a live pub/sub architecture. It evolves across four research phases (temporary decision), progressively introducing temporal complexity to stress-test inference robustness.

---

## Anti-Data-Leakage Architecture

The ground-truth attitude is generated from two hidden interaction variables — `content` and `politeness` — that are **never observed by the classifier**.

The generated CSV files do contain these variables for reproducibility and offline analysis. However, the training script explicitly selects only behavioral features:

```python
features = df[['length', 'latency', 'sentiment']].values  # content and politeness never used
```

In the live pipeline, this is enforced structurally: Node B subscribes only to `/agent_observations`. Content, politeness, and mood are never published to any topic Node B can access — they exist only inside Node A. The constraint is **auditable in code and enforced by the architecture**.

---

## System Architecture

```
┌─────────────────────────────┐      /agent_observations      ┌──────────────────────────────┐
│   Node A: Simulator         │ ─────────────────────────────▶│   Node B: Inference Engine   │
│   (Python / rclpy)          │                               │   (Python / rclpy)           │
│                             │      /agent_ground_truth      │                              │
│   - Generates attitude from │ ──────────────┐               │   - Loads PyTorch MLP        │
│     content + politeness    │               │               │   - Standardizes features    │
│   - Samples behavioral X    │               │               │   - Publishes predictions    │
│   - content/politeness      │               ▼               └──────────┬───────────────────┘
│     never leave Node A      │  ┌────────────────────────┐             │ /agent_prediction
└─────────────────────────────┘  │  Node C: Diagnostic    │◀────────────┘
                                 │  Dashboard             │
                                 │  (Python / rclpy)      │
                                 │                        │
                                 │  - Matches GT + pred   │
                                 │  - Running accuracy    │
                                 │  - Per-class metrics   │
                                 └────────────────────────┘
```

---

## Core Formulation

Two hidden interaction factors drive attitude generation:

- **content** $c_t \in [-1, 1]$: interaction valence
- **politeness** $p_t \in [0, 1]$: interaction tone

$$\text{score}_t = w_c \cdot c_t + w_p \cdot p_t \quad (w_c = 0.7,\ w_p = 0.3)$$

$$\text{Attitude}_t = \begin{cases} \text{Friendly} & \text{score}_t \geq \tau_{\text{high}} \\ \text{Indifferent} & \tau_{\text{low}} < \text{score}_t < \tau_{\text{high}} \\ \text{Hostile} & \text{score}_t \leq \tau_{\text{low}} \end{cases}$$

Behavioral signals are sampled from attitude-conditioned distributions with controlled overlap (targeting ~84% accuracy):

| Feature | Distribution | Key design choice |
|---|---|---|
| `length` | Log-normal | Longer responses → Friendly |
| `latency` | Log-normal | Slower responses → Hostile |
| `sentiment` | Beta | High intensity for **both** Friendly & Hostile; flat for Indifferent |

Friendly and Hostile share the same sentiment distribution — the model must rely on latency and length to distinguish them.

---

## Technical Stack

| Layer | Technology |
|---|---|
| Middleware | ROS2 Jazzy (Ubuntu 24.04 / WSL2) |
| AI Backend | PyTorch · scikit-learn |
| Languages | Python |
| Build System | colcon |
| Node Communication | `std_msgs/Float32MultiArray` · `std_msgs/String` |

---

## Project Structure

```
attitude_inference/
├── attitude_inference/
│   ├── simulator.py             # Node A
│   ├── inference_node.py        # Node B
│   ├── diagnostic_node.py       # Node C
│   └── configs/
│       └── sim_params.py
├── scripts/
│   ├── generate_data.py
│   └── train_phase1.py
├── models/
│   └── confusion_matrix.png
├── package.xml
└── setup.py
```

---

## Research Phases

### Phase 1 — Baseline: Stateless Threshold Model ✅

Each attitude is generated independently from the current interaction score — no memory of previous states. An MLP (`3 → 16 → 8 → 3`) is trained offline on `X = [length, latency, sentiment]` and deployed live in Node B.

**Result:** 84% validation accuracy, ~83–84% live accuracy via Node C over 700+ samples.

```
              precision    recall  f1-score
    Friendly       0.84      0.85      0.82
 Indifferent       0.89      0.88      0.90
     Hostile       0.79      0.79      0.80
    accuracy                           0.84
```

**Live pipeline observations (Node C, 710 samples at 1Hz):**
- Overall accuracy stabilizes at ~83–84%, consistent with validation (84%).
- Friendly is the best-recovered class (86% live recall) — the model reliably uses latency and length to separate it from Hostile despite sharing the same sentiment distribution.
- Hostile→Friendly is the largest single error — the shared sentiment distribution means the model must rely entirely on latency and length to distinguish them.
- Friendly→Indifferent confusion is nearly absent, confirming that sentiment cleanly separates Friendly from Indifferent.
- Indifferent is the majority class (~40% of samples) — a structural consequence of the threshold design and always-positive politeness range. This reflects a realistic trait: neutrality is the most common baseline state.

---

### Phase 2 — State Persistence: First-Order Inertia Model 🔄 *(in progress)*

The simulator introduces attitude persistence — the agent's state now depends on its previous state:

$$u_t = w_c c_t + w_p p_t', \quad s_{t+1} = \alpha \cdot a_t + (1 - \alpha) \cdot u_t$$

where $a_t \in \{-1, 0, +1\}$ encodes the previous attitude and $\alpha$ controls inertia strength. The next state depends only on the current state and current input — there is no dependency on earlier history. The same Phase 1 MLP is used unchanged to isolate the effect of world dynamics.

**Key experiment:** Sweep $\alpha \in \{0.0, 0.3, 0.6, 0.9\}$ and observe via Node C how accuracy and per-class confusion shift.

---

### Phase 3 — Internal Dynamics: Latent Mood Drift *(planned)*

A hidden mood variable $\text{mood}_t \in [0, 1]$ drifts stochastically and perturbs attitude transitions:

$$\text{mood}_{t+1} = \text{clip}(\text{mood}_t + \epsilon,\ 0, 1), \quad s_{t+1} = \alpha \cdot a_t + (1 - \alpha)\bigl(u_t + \beta(\text{mood}_t - 0.5)\bigr)$$

The MLP remains unchanged. The goal is to find the **inference floor** — the drift scale at which behavioral signals alone become insufficient regardless of model quality.

---

### Phase 4 — Advanced Extensions *(future work)*

**A) Sliding Window** — concatenate last $k=5$ observations (15D input), retrain MLP.

**B) Sequence Models** — replace MLP with LSTM, implement circular buffer in ROS2 subscriber.

**C) LibTorch Deployment** — export model via `torch.jit.trace`, load in C++ ROS2 node.

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| Confusion matrix | Per-class error patterns |
| Per-class precision / recall | Focus on Hostile recall |
| Live accuracy via Node C | Real-time pipeline validation |
| Accuracy vs. α curve | Phase 2: effect of inertia |
| Accuracy vs. drift scale | Phase 3: degradation under hidden noise |

---

## Running the System

```bash
# 1. generate data and train (run once)
cd ~/aai_ws/src/attitude_inference
python3 scripts/generate_data.py
python3 scripts/train_phase1.py

# 2. build
cd ~/aai_ws
colcon build --packages-select attitude_inference
source install/setup.bash

# 3. run — three terminals, source setup.bash in each
ros2 run attitude_inference simulator
ros2 run attitude_inference inference
ros2 run attitude_inference diagnostic
```

---

## Design Decisions

**Why ROS2?** The node architecture enforces the anti-leakage constraint structurally and mirrors real robotics deployment patterns.

**Why simulated data?** Full control over overlap, inertia, and drift independently.

**Why keep the MLP fixed across Phases 1–3?** The research question is about the world's complexity, not the model's capacity. Holding the model constant isolates the effect of inertia and mood drift. Phase 4 will then introduce LSTM to test whether a temporal model can recover the accuracy lost in earlier phases.

**Why no language?** Excluding language forces the system to operate on structural behavioral patterns — a harder and more generalizable problem.

---

*Formatted and revised by Claude Sonnet 4.6*
