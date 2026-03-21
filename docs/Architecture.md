---
description: Comprehensive structural design for RNA 3D coordinate generation and TM-Score loss approximation.
---

# RNA 3D FOLDING ARCHITECTURE (Deepmind & Rosetta Influences)

## 1. Core Principles
The objective is to accurately map a dynamic length 1D sequence (A,C,G,U) into 3D Euclidean space (x1,y1,z1 ... x5,y5,z5), optimized for the US-align TM-Score. The problem shares direct theoretical intersections with AlphaFold3's diffusion and earlier RoseTTAFold RNA implementations.

## 2. Mermaid Structural Logic
To maintain strict INTJ architectural overview, this pipeline is compartmentalized.

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'primaryColor': '#0d1117', 'edgeLabelBackground': '#161b22', 'lineColor': '#58a6ff'}}}%%
graph TD
    classDef external fill:#1f2428,stroke:#58a6ff,stroke-width:2px,color:#e6edf3;
    classDef logic fill:#2ea043,stroke:#3fb950,stroke-width:2px,color:#ffffff;
    classDef data fill:#8957e5,stroke:#a371f7,stroke-width:2px,color:#ffffff;
    classDef metric fill:#d73a49,stroke:#f85149,stroke-width:2px,color:#ffffff;

    subgraph Data Pipeline
        Seq[RNA Sequences .csv]:::external --> Tokenizer{"Tokenizer (0-4)"}:::data
        MSA[MSA .fasta]:::external --> MSAEmb[Evolutionary Features]:::data
        coord[Experimental coords]:::external --> TargetTensor(C1' x, y, z)
    end

    subgraph Model Architecture
        Tokenizer --> Embed["1D Sequence Embedder"]:::logic
        MSAEmb --> Embed
        Embed --> LLM["Transformer Backbone\n(Sequence -> Sequence)"]:::logic
        LLM --> Pair["2D Pair/Distogram Extractor\n(Axial Attention)"]:::logic
        LLM --> IPA["Invariant Point Attention\nor SE3 Transformer"]:::logic
        Pair --> IPA
        IPA --> OutCoords("Predicted C1' x,y,z")
    end

    subgraph Objective & Inference
        OutCoords --> Loss{"Loss Function\n(FAPE / Smooth TM-Score)"}:::metric
        TargetTensor --> Loss
        
        OutCoords --> Diff{"Diffusion or MCMC Sampling"}
        Diff --> Pred1(Structure 1)
        Diff --> Pred2(Structure 2)
        Diff --> Predn(Structure 5)
    end
```

## 3. Data Flow Specification

### 3.1 Tokenization
RNA nucleotides are mapped: `A -> 0, C -> 1, G -> 2, U -> 3, N/Other -> 4`. Lengths vary significantly; we pad to a sequence boundary and use attention masks in the transformer layers.

### 3.2 Feature Embeddings (The Backbone)
We employ a standard Transformer or Performer (if sequences exceed O(N^2) memory bounds). 
- **1D Track:** Captures sequence context.
- **2D Track:** Constructs pairwise distance maps. Critical in RNA base-pairing (e.g., canonical Watson-Crick vs. Hoogsteen/Wobble geometries).

### 3.3 The SE(3) Equivariant 3D Projection
Instead of regressing coordinates directly with an MLP, which breaks translational and rotational invariance, we use **Invariant Point Attention (IPA)** or a basic Graph Neural Network applied on top of the 2D pair tracking. The model refines a "point gas" of atoms by predicting local frame updates.

### 3.4 The 5-Structure Sampler
The competition mandates submitting 5 distinct structural configurations per sequence. RNA molecules are biologically dynamic (e.g., riboswitches). By injecting latent noise into the final projection layers or utilizing a conditioned diffusion head, we extract multiple possible minimum-energy structural configurations.

### 3.5 Evaluation & Loss Function
TM-Score involves maximum alignment logic which is discontinuous and non-differentiable. We approximate structural loss using:
- **Frame Aligned Point Error (FAPE):** Computes distances under local reference frames.
- **Distogram Cross-Entropy:** Penalizes incorrect pairwise distance binnings.
