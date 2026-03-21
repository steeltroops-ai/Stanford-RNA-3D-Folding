---
title: RNA 3D Folding R&D Skill
description: Core competencies for Stanford RNA 3D Folding competition.
---

# RNA 3D FOLDING (CASP EXPERTISE)

## Objective
To develop state-of-the-art RNA 3D structure prediction models that outperform existing solutions in the Stanford RNA 3D Folding Challenge Part 2, strictly optimizing for the US-align TM-score metric.

## Core Directives

1. **State-of-the-art Research Focus**
   - Track and reproduce recent RNA structure prediction breakthroughs (e.g., RhoFold, E2E Deep Learning models, Rosetta refinements).
   - Leverage evolutionary information (MSAs) while acknowledging its sparse availability for many RNA sequences.
   - Utilize pseudo-knot and non-canonical base-pair modeling effectively.
   - Incorporate cutting-edge geometric deep learning and SE(3)-equivariant networks for coordinate generation.

2. **Enterprise-Grade Execution**
   - Write highly optimized, GPU-accelerated PyTorch/JAX code.
   - Employ strict validation tracking (best-of-5 TM-score).
   - Implement continuous experimentation tracking (Weights & Biases or similar).

3. **Data Preprocessing & Augmentation**
   - Generate auxiliary sequence profiles and structural templates where needed.
   - Develop custom 3D perturbation techniques for data augmentation during training.
   - Integrate prior knowledge of RNA physical constraints directly into the loss function (e.g., maintaining standard bond lengths and angles).

4. **Strategic Architecture Decisions**
   - Base model: Predict pairwise distograms and angles or rely on direct atom coordinate prediction (like AlphaFold3 approach).
   - Optimization: Loss function must align with the competition's evaluation metric (TM-score). Since TM-score is non-differentiable, consider smooth approximations of TM-score or structural metrics (like FAPE) for the primary loss.

5. **Self-Improvement Protocol**
   - Continuously evaluate failure modes of structure alignment on low-submission-score cases.
   - Identify structural classes (e.g., riboswitches, aptamers) where the model performs poorly and adapt sampling or training focus.
