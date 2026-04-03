---
description: Comprehensive structural design for RNA 3D coordinate generation and TM-Score loss approximation.
---

# RNA 3D FOLDING ARCHITECTURE

## Executive Summary

**Current Status: Phase 2 SOTA Architecture (Self-Fixing Recycling Transformer)**

The pipeline has evolved from a naive sequence-to-coordinate MLP into a multi-pass geometric reasoning engine.
This document tracks the current implementation, planned upgrades, and research references driving each decision.

---

## 1. Current Architecture (Implemented & Verified)

### 1.1 Pipeline Overview

| Cell | Module | Status | Description |
|------|--------|--------|-------------|
| 0 | `00_install_dependencies.py` | DONE | Pure Python `subprocess` installer (kagglehub, plotly, einops) |
| 1 | `01_env_setup.py` | DONE | Kaggle auth, dataset mount detection, selective CSV download |
| 2 | `02_data_pipeline.py` | DONE | O(1) geometric hash-map of PDB C1' coordinates from `train_labels.csv` |
| 2a | `02a_data_eda.py` | DONE | Nucleotide frequency analysis, label column audit |
| 2b | `02b_data_visualization.py` | DONE | Sequence length distributions, 3D coordinate scatter plots |
| 3 | `03_model_backbone.py` | DONE | Self-Fixing Recycling Transformer w/ 2D Pairwise Distogram |
| 4 | `04_training_loop.py` | DONE | dRMSD loss, AdamW + CosineAnnealing, 4-panel training dashboard |
| 5 | `05_submission_pipeline.py` | DONE | 5-structure stochastic inference, Kaggle CSV formatter |

### 1.2 Model Architecture (Current)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'primaryColor': '#0d1117', 'edgeLabelBackground': '#161b22', 'lineColor': '#58a6ff'}}}%%
graph TD
    classDef data fill:#8957e5,stroke:#a371f7,stroke-width:2px,color:#ffffff;
    classDef logic fill:#2ea043,stroke:#3fb950,stroke-width:2px,color:#ffffff;
    classDef math fill:#d73a49,stroke:#f85149,stroke-width:2px,color:#ffffff;
    classDef external fill:#1f2428,stroke:#58a6ff,stroke-width:2px,color:#e6edf3;

    subgraph Input ["Input Processing"]
        Seq["RNA Sequence Tokens (A=0,C=1,G=2,U=3)"]:::external
        Seq --> Emb["nn.Embedding + Positional Encoding"]:::data
    end

    subgraph Recycling ["Iterative Self-Fixing Loop (x3 cycles)"]
        Emb --> Fuse["Base Embedding + Spatial State Feedback"]:::logic
        Fuse --> TF["TransformerEncoder (2 layers, 4 heads)"]:::logic
        TF --> Pair["PairwiseOuterProduct (N x N Distogram)"]:::logic
        Pair --> Collapse["Relational Edge Collapse (sum dim=2)"]:::logic
        TF --> Cat["Concatenate 1D + 2D Context"]:::logic
        Collapse --> Cat
        Cat --> Delta["Geometric Physics Head (SiLU -> Delta xyz)"]:::math
        Delta --> Update["coords += delta (Self-Correction)"]:::math
        Update --> StateEnc["coord_state_encoder (3 -> d_model)"]:::logic
        StateEnc --> Fuse
    end

    subgraph Loss ["Loss & Output"]
        Update --> DRMSD["dRMSD Loss (SE3-Invariant, Huber)"]:::math
        GT["PDB Ground Truth Coordinates"]:::external --> DRMSD
    end
```

### 1.3 Key Design Decisions (Implemented)

| Feature | Technique | Why |
|---------|-----------|-----|
| **Loss Function** | dRMSD (Pairwise Distance Matrix + Smooth L1) | SE(3) invariant -- rotation/translation blind |
| **Self-Fixing** | Iterative Structural Recycling (3 passes) | Mirrors AlphaFold2's Evoformer recycling |
| **2D Pairing** | PairwiseOuterProduct (outer sum) | Forces Watson-Crick / pseudoknot awareness |
| **Coordinate Output** | Delta-force accumulation (not absolute regression) | Physically grounded spatial updates |
| **Optimizer** | AdamW + CosineAnnealing + Gradient Clipping (0.5) | Prevents NaN, enables warm restarts |
| **NaN Handling** | Explicit `torch.isnan` masking in loss | PDB experimental data has missing atoms |

---

## 2. Planned Architecture Upgrades (Research-Backed)

### 2.1 Rotary Positional Embeddings (RoPE)

**Current:** Standard sinusoidal positional encoding (Vaswani et al., 2017).
**Upgrade:** Rotary Position Embeddings encode relative position directly into the attention QK dot product.

**Why:** RNA folding cares about *relative* distances between nucleotides, not absolute position indices. RoPE naturally encodes relative displacement, improving generalization to unseen sequence lengths.

> Reference: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021). arXiv:2104.09864

### 2.2 SwiGLU Feedforward Blocks

**Current:** Standard FFN with GELU activation.
**Upgrade:** Replace the Transformer FFN with SwiGLU (Swish-Gated Linear Unit).

**Why:** SwiGLU consistently outperforms GELU/ReLU FFNs in modern architectures (LLaMA, PaLM, Gemini). The gating mechanism allows the network to selectively amplify or suppress feature dimensions, improving gradient flow in deep stacks.

> Reference: Shazeer, "GLU Variants Improve Transformer" (2020). arXiv:2002.05202

### 2.3 Mixture-of-Experts (MoE) Sparse Layers

**Current:** All parameters are active for every token (dense computation).
**Upgrade:** Replace select FFN layers with sparsely-gated Mixture-of-Experts.

**Why:** RNA structures vary wildly. A tRNA has completely different topology from a riboswitch. MoE lets the network route different structural classes through specialized expert sub-networks without increasing per-token compute cost. This is how Mixtral, GPT-4, and DeepSeek achieved massive scale.

> Reference: Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models" (2022). arXiv:2101.03961

### 2.4 Triangular Multiplicative Updates (AlphaFold Pairformer)

**Current:** Simple outer-sum for pair representation construction.
**Upgrade:** Implement Triangular Multiplicative Updates from AlphaFold2's Evoformer.

**Why:** The outer-sum construction is mathematically shallow. It misses higher-order geometric relationships.
Triangular updates enforce a critical physical constraint: if atom A is close to atom B, and atom B is close to atom C, then atom A should be close to atom C (triangle inequality). This is the single most important geometric axiom for accurate protein/RNA folding.

> Reference: Jumper et al., "Highly accurate protein structure prediction with AlphaFold" (2021). Nature 596, 583-589.

### 2.5 Flow Matching for Multi-Conformer Generation

**Current:** Dropout-based stochastic variance for 5-structure generation.
**Upgrade:** Conditional Flow Matching (CFM) generative head.

**Why:** Dropout sampling produces nearly identical structures with minor noise. True RNA dynamics require sampling from a learned probability distribution over conformational space. Flow matching (SimpleFold, 2025) generates diverse, physically valid structures by learning vector fields that transport noise to structured coordinates, and is simpler/faster than diffusion.

> Reference: Lipman et al., "Flow Matching for Generative Modeling" (2023). ICLR 2023.

### 2.6 Confidence Head (pLDDT Scoring)

**Current:** No per-residue confidence estimation.
**Upgrade:** Auxiliary prediction head outputting per-residue Local Distance Difference Test (pLDDT).

**Why:** AlphaFold's pLDDT head lets the model explicitly communicate which residues it is confident about vs uncertain. During inference, low-confidence regions can be re-sampled or weighted differently, improving the 5-structure ensemble quality.

> Reference: Jumper et al. (2021), AlphaFold2 Supplementary Methods.

---

## 3. Training Configuration & Scaling Plan

### 3.1 Compute Requirements

| Config | Subset | Epochs | Est. Time | Expected Loss |
|--------|--------|--------|-----------|---------------|
| CPU Prototype | 32 seqs | 10 | ~5 min | 25-30 (validation) |
| GPU P100 (Kaggle) | 1000 seqs | 50 | ~2 hours | 10-15 |
| GPU P100 Full | 5716 seqs | 100 | ~8-12 hours | 5-8 (competitive) |
| 2x T4 Full + MoE | 5716 seqs | 200 | ~16 hours | 2-4 (top quartile) |

### 3.2 Learning Rate Strategy

- **Warmup:** Linear warmup over first 5% of training steps (prevents early destabilization)
- **Decay:** Cosine annealing to `eta_min=1e-6` (currently implemented)
- **Weight Decay:** `1e-4` via AdamW (regularization against overfitting on small PDB dataset)

---

## 4. Implementation Roadmap

```mermaid
%%{init: {'theme': 'dark'}}%%
gantt
    title RNA 3D Folding Implementation Phases
    dateFormat X
    axisFormat %s
    
    section Phase 1 (DONE)
    Data Pipeline & EDA          :done, p1a, 0, 1
    Baseline Transformer         :done, p1b, 1, 2
    dRMSD Loss + NaN Handling    :done, p1c, 2, 3
    
    section Phase 2 (DONE)
    2D Pairwise Distogram        :done, p2a, 3, 4
    Self-Fixing Recycling Loop   :done, p2b, 4, 5
    SE3 Delta-Force Head         :done, p2c, 5, 6
    Training Dashboard           :done, p2d, 6, 7
    
    section Phase 3 (NEXT)
    RoPE Positional Encoding     :active, p3a, 7, 8
    SwiGLU FFN Blocks            :active, p3b, 7, 8
    Triangular Multiplicative    :p3c, 8, 10
    Confidence Head pLDDT        :p3d, 9, 10
    
    section Phase 4 (ADVANCED)
    Flow Matching Conformers     :p4a, 10, 12
    MoE Sparse Routing           :p4b, 10, 12
    Full Dataset GPU Training    :p4c, 12, 14
```

## 5. Immediate Engineering Directives

1. **`03_model_backbone.py`**: Integrate RoPE and SwiGLU into the TransformerEncoderLayer.
2. **`04_training_loop.py`**: The 4-panel dashboard is now live. Scale epochs to 50+ on GPU.
3. **`02_data_pipeline.py`**: Implement training/validation split using `temporal_cutoff` column.
4. **`03_model_backbone.py`**: Add pLDDT confidence auxiliary head for per-residue quality scoring.
