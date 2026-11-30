# Physical-Layer UAV RF Fingerprinting & Same-Frequency Rogue-Drone Detection

**Research Project | BITS Pilani (Pilani Campus)**
*Author: Durva Kulkarni*

## Overview
A self-supervised Graph Neural Network (**GraphSAGE + GraphCL**) framework for physical-layer RF hardware fingerprinting and same-frequency rogue-drone detection. Given raw complex In-phase/Quadrature (I/Q) transmissions, the system learns hardware-specific embeddings of legitimate UAV transmitters **without requiring labeled attacker data during training**, flagging unseen same-frequency attackers via manifold anomaly scoring.

## Method & Pipeline
1. **Raw I/Q Ingestion (100M+ Complex Samples):**
   - Extracts burst-level transmissions from raw RF captures: **196 legitimate transmissions** (`50M` complex I/Q samples) and **401 attacker transmissions** (`50M` complex I/Q samples).
2. **Constellation Geometry & RF Descriptor Extraction:**
   - Computes amplitude, unwrapped phase, instantaneous frequency, loop thickness, curvature, drift, I/Q skewness & kurtosis, eccentricity, frequency jitter/wander, oscillator stability, phase jumps, and 3-axis PCA descriptors.
3. **Dual-Relation RF Trajectory Graph Construction:**
   - Converts each I/Q burst into a PyTorch Geometric graph (`2,048` nodes, `12,287` edges, `7`-dim per-node RF feature vectors) capturing temporal transitions and I/Q-space k-NN neighborhood geometry.
4. **Self-Supervised Representation Learning (`GraphSAGE` + `GraphCL`):**
   - 3-layer `SAGEConv` encoder with `global_mean_pool` trained contrastively on legitimate UAV graphs only, outputting **128-dimensional L2-normalized RF hardware fingerprints**.
5. **Anomaly Detection & Forensic Validation:**
   - Defines a legitimate manifold boundary using the `3σ` distance threshold around legitimate embeddings and evaluates unseen attacker transmissions against the same trained encoder.

## Verified Experimental Results

| Metric | Measured Value |
| :--- | :--- |
| Legitimate Transmissions Analyzed | `196` bursts (`50,000,000` complex I/Q samples) |
| Attacker Transmissions Analyzed | `401` bursts (`50,000,000` complex I/Q samples) |
| Trajectory Graph Size (per burst) | `2,048` nodes, `12,287` edges |
| Fingerprint Embedding Dimension | `128` |
| Same-Drone Embedding Cosine Similarity (`tx_0000` vs `tx_0001`) | `0.999994` |
| Legitimate Manifold Mean / Std Distance | `0.001595` / `0.000721` |
| Legitimate `3σ` Detection Threshold | `0.003757` |
| Unseen Attacker Distance to Legitimate Manifold | `0.343682` |
| **Attacker Distance / Legitimate Threshold Ratio** | **`91.48x` (Detected)** |

## Repository Structure
- `UAV_RF_Fingerprinting_GraphCL.ipynb` — Complete end-to-end I/Q extraction, constellation geometry analysis, PyG graph construction, GraphSAGE + GraphCL training, unseen attacker detection, and 24-feature RF forensic comparison.
- `requirements.txt` — Core Python dependencies.

## Quick Start
```bash
pip install -r requirements.txt
```
Open `UAV_RF_Fingerprinting_GraphCL.ipynb` in Google Colab or Jupyter and point `file_path` to your local `.mat` RF I/Q capture files.
