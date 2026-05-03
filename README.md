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

The system is built as a modular **ROS2 pipeline** on Ubuntu 24.04 (WSL2), integrating a PyTorch MLP classifier into a live pub/sub architecture. It evolves across five research phases, progressively introducing temporal complexity to stress-test inference robustness.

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
┌───────────────────────────────────────────────┐
│  Node A · Simulator                           │
│                                               │
│  · Computes attitude from content+politeness  │
│  · Samples X = [latency, length, sentiment]   │
│  ⚠ content / politeness / mood               │
│    never leave this node                      │
└───────────────────────────────────────────────┘
         │                        │
         │ /agent_observations    │ /agent_ground_truth
         │ Float32MultiArray      │ String
         ▼                        │
┌─────────────────────────┐       │
│  Node B · Inference     │       │
│                         │       │
│  · Runs PyTorch MLP     │       │
│  · Standardizes input   │       │
│  · Publishes prediction │       │
└─────────────────────────┘       │
         │                        │
         │ /agent_prediction      │
         │ String                 │
         ▼                        ▼
┌───────────────────────────────────────────────┐
│  Node C · Diagnostic Dashboard                │
│                                               │
│  · Matches ground truth + prediction          │
│  · Tracks running accuracy                    │
│  · Reports per-class metrics                  │
└───────────────────────────────────────────────┘
```

---

## Core Formulation

Two hidden interaction factors drive attitude generation:

- **content** $c_t \in [-1, 1]$: interaction valence
- **politeness** $p_t \in [0, 1]$: interaction tone

$$\text{score}_t = w_c \cdot c_t + w_p \cdot p_t \quad (w_c = 0.7,\ w_p = 0.3)$$

$$\text{Attitude}_t = \begin{cases} \text{Friendly} & \text{score}_t \geq \tau \\ \text{Indifferent} & |\text{score}_t| < \tau \\ \text{Hostile} & \text{score}_t \leq -\tau \end{cases}$$

Behavioral signals are sampled from attitude-conditioned distributions with controlled overlap (targeting ~95% accuracy at Phase 1 baseline):

| Feature | Distribution | Parameters | Key design choice |
|---|---|---|---|
| `length` | Log-normal | F: µ=3.9 σ=0.6 · I: µ=3.2 σ=0.7 · H: µ=2.5 σ=0.6 | Longer responses → Friendly |
| `latency` | Log-normal | F: µ=0.1 σ=0.4 · I: µ=1.4 σ=0.5 · H: µ=2.9 σ=0.4 | Slower responses → Hostile |
| `sentiment` | Beta | F: α=6 β=2 · I: α=3 β=3 · H: α=6 β=2 | High intensity for **both** Friendly & Hostile; flat for Indifferent |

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

### Phase 1 — Baseline: Stateless MLP Comparison ✅

Each attitude is generated independently from the current interaction score — no memory of previous states. Three MLP architectures are trained offline on `X = [length, latency, sentiment]` and compared to identify the best-performing model for deployment in Node B.

**Architectures compared:**

| Architecture | Parameters |
|---|---|
| `3 → 8 → 3` | Shallow |
| `3 → 16 → 8 → 3` | Medium |
| `3 → 32 → 16 → 8 → 3` | Deep |

**Target:** ~95% validation accuracy on the best architecture.

**Results — architecture comparison:**

| Architecture | Accuracy | Friendly P/R/F1 | Indifferent P/R/F1 | Hostile P/R/F1 |
|---|---|---|---|---|
| `3 → 8 → 3` (shallow) | 95% | 0.93 / 0.96 / 0.94 | 0.97 / 0.97 / 0.97 | 0.94 / 0.93 / 0.93 |
| `3 → 16 → 8 → 3` (medium) | 95% | 0.94 / 0.95 / 0.94 | 0.97 / 0.97 / 0.97 | 0.94 / 0.92 / 0.93 |
| `3 → 32 → 16 → 8 → 3` (deep) | 95% | 0.95 / 0.93 / 0.94 | 0.96 / 0.98 / 0.97 | 0.93 / 0.93 / 0.93 |

All three architectures converge to 95% accuracy with near-identical per-class metrics — architectural depth has no benefit on this 3-feature, 3-class problem. **Shallow (`3 → 8 → 3`) is selected as the baseline for all subsequent phases** as the simplest model that achieves the performance ceiling.

```
Classification Report — shallow (selected baseline):
              precision    recall  f1-score   support
    Friendly       0.93      0.96      0.94      1332
 Indifferent       0.97      0.97      0.97      1388
     Hostile       0.94      0.93      0.93      1780
    accuracy                           0.95      4500
   macro avg       0.95      0.95      0.95      4500
weighted avg       0.95      0.95      0.95      4500
```

**Training configuration (fixed across all MLP phases):**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 100 |
| Batch size | 32 |
| Loss function | CrossEntropyLoss |
| Random seed | 42 |

**Evaluation outputs:**
- Architecture comparison table (accuracy, precision, recall, F1 per class)
- Training and validation loss curves per architecture
- Confusion matrix for best architecture
- Per-class precision / recall / F1 — F1 is the harmonic mean of precision and recall, capturing both how many predictions are correct and how many true cases are caught; more informative than accuracy alone when class sizes are unequal
- Live accuracy via Node C

**Live pipeline observations (Node C, 4500 samples at 1Hz):**
- Overall accuracy stabilizes at ~94.6%, consistent with validation accuracy (95%).
- Hostile is the best-recovered class (96.3% live recall) — latency separation is strong enough to reliably distinguish it from Friendly and Indifferent.
- Indifferent has the lowest recall (92.8%) — sits between Friendly and Hostile in the latency/length space, making it the most ambiguous class.
- Friendly recall is 95.2%, confirming the model reliably separates it from Hostile despite sharing the same sentiment distribution.

---

### Phase 2 — State Persistence: First-Order Inertia Model 🔄 *(in progress)*

The simulator introduces attitude persistence — the agent's state now depends on its previous state:

$$u_t = w_c c_t + w_p p_t, \quad s_{t+1} = \alpha \cdot a_t + (1 - \alpha) \cdot u_t$$

where $a_t \in \{-1, 0, +1\}$ encodes the previous attitude and $\alpha$ controls inertia strength.

**Two-stage experiment:**

1. Deploy the best Phase 1 MLP unchanged — isolates the effect of world dynamics on a stateless model
2. Retrain MLP on inertia-generated data — tests whether a model trained on sequential data recovers accuracy

**Key experiment:** Sweep $\alpha \in \{0.0, 0.3, 0.6, 0.9\}$ across both stages.

**Evaluation outputs:**
- Accuracy vs. $\alpha$ curve (for both stages)
- Confusion matrix per $\alpha$ value
- Per-class precision / recall / F1 per $\alpha$ value

---

### Phase 3 — Internal Dynamics: Latent Mood Drift *(planned)*

A hidden mood variable $\text{mood}_t \in [0, 1]$ drifts stochastically and perturbs attitude transitions. Mood is initialised at 0.5 and evolves as:

$$\text{mood}_{t+1} = \text{clip}(\text{mood}_t + \epsilon,\ 0, 1), \quad \epsilon \in \{-1, 0, +1\} \times \text{scale}$$

The full attitude score update becomes:

$$s_{t+1} = \alpha \cdot a_t + (1 - \alpha)\bigl(u_t + \beta(\text{mood}_t - 0.5)\bigr)$$

**Fixed parameters:** $\alpha = 0.6$, $\beta = 0.3$

**Key experiment:** Sweep drift scale $\in \{0.0, 0.1, 0.3, 0.5\}$ using the best Phase 1 MLP unchanged. Scale = 0.0 serves as the clean baseline (mood fixed at 0.5, no perturbation).

**Goal:** Find the **inference floor** — the drift scale at which behavioral signals alone become insufficient regardless of model quality.

**Evaluation outputs:**
- Accuracy vs. drift scale curve
- Confusion matrix per scale value
- Per-class precision / recall / F1 per scale value

---

### Phase 4 — Temporal Models: Window MLP and LSTM *(planned)*

Tests whether models that explicitly exploit temporal structure can recover the accuracy lost under mood drift.

**A) Sliding Window MLP** — concatenate last $k=5$ observations (15D input), retrain MLP. Each forward pass is independent; history is encoded by position in the flat input vector.

**B) LSTM** — replace MLP with an LSTM that maintains a hidden state across timesteps. Unlike the window MLP, the LSTM learns what to remember and carry forward, handling arbitrary-length dependencies.

**Data:** Phase 3 data across all four drift scales $\in \{0.0, 0.1, 0.3, 0.5\}$, with $\alpha = 0.6$ and $\beta = 0.3$ fixed. Both models are evaluated on the same data as the stateless MLP from Phase 3 to produce a direct comparison at each scale.

**Evaluation outputs:**
- Accuracy vs. drift scale curve — one line per model (stateless MLP, window MLP, LSTM)
- Accuracy comparison table per drift scale
- Confusion matrix per model
- Per-class precision / recall / F1 per model

---

### Phase 5 — Probabilistic Inference: Gaussian HMM *(planned)*

A Gaussian HMM is fitted to observation sequences to model the discrete attitude dynamics directly. The HMM assumes:

- 3 hidden states corresponding to Friendly / Indifferent / Hostile
- A 3×3 transition matrix $A$ capturing attitude persistence
- A Gaussian emission distribution per hidden state over $X = [\text{latency}, \text{length}, \text{sentiment}]$

At inference time, the Viterbi algorithm finds the most likely hidden state sequence given the full observation trajectory — strictly more powerful than per-step MLP inference.

**Key validation:** The learned transition matrix is compared against the empirical ground-truth transition matrix computed from long simulator runs. If the HMM recovers a transition matrix close to the ground truth from observations alone, this constitutes a strong result.

**Known limitation:** The HMM assumes a fixed transition matrix, but Phase 3 mood drift makes the true dynamics mood-dependent. The HMM learns an average over all mood states — a deliberate approximation whose failure mode is itself a meaningful finding.

The anti-data-leakage constraint is fully preserved: the HMM is fitted only on observation sequences $X$ and never observes attitude labels, content, politeness, or mood during training.

**Evaluation outputs:**
- Learned transition matrix (3×3)
- Ground-truth empirical transition matrix for comparison
- Accuracy vs. drift scale curve (compared against Phase 4 models)
- Confusion matrix
- Per-class precision / recall / F1

---

## Evaluation Metrics

| Metric | Phase |
|---|---|
| Architecture comparison table | Phase 1 |
| Training / validation loss curves | Phase 1 |
| Training configuration | Phase 1 |
| Confusion matrix | All phases |
| Per-class precision / recall / F1 | All phases |
| Live accuracy via Node C | All phases |
| Accuracy vs. $\alpha$ curve | Phase 2 |
| Accuracy vs. drift scale curve | Phase 3, 4, 5 |
| Window MLP vs. LSTM comparison | Phase 4 |
| Learned vs. ground-truth transition matrix | Phase 5 |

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

**Why compare three MLP architectures at Phase 1?** To demonstrate that architectural depth has diminishing returns on a low-dimensional problem, and to establish a principled baseline before introducing temporal complexity.

**Why keep the MLP fixed across Phases 1–3?** The research question is about the world's complexity, not the model's capacity. Holding the model constant isolates the effect of inertia and mood drift. Phases 4 and 5 then introduce temporal models to test whether sequence-aware inference can recover the lost accuracy.

**Why no language?** Excluding language forces the system to operate on structural behavioral patterns — a harder and more generalizable problem.

---

*Formatted and revised by Claude Sonnet 4.6*