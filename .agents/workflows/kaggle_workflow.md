---
description: Pipeline for building and updating Kaggle notebooks incrementally using numbered execution cells.
---

# SEQUENTIAL CELL EXECUTION WORKFLOW

## Overview
This workflow dictates the iterative logic creation for notebook construction. In Kaggle and Colab, variable scope is linear. To prevent circular dependencies, logic MUST be built, injected, and executed sequentially, following the numeric prefix naming convention (`01_...`, `02_...`).

## Professional Notebook Generation
The compiled `colab_kaggle_notebook.ipynb` must adhere to enterprise-grade presentation standards.
1. The notebook must **hide** all internal system naming conventions (e.g. `02_data_pipeline.py`).
2. Generated headers must be converted to professional syntax (e.g., `## 2. Data Pipeline`).
3. Code outputs should be strictly limited to the necessary models and avoid referencing `src/` modules natively in the presentation view.

## File Architecture Convention
Any logic added to the pipeline must exist in the `src/` directory explicitly ordered by execution phase:
- `src/01_env_setup.py` (Kagglehub auth, pip installs)
- `src/02_data_pipeline.py` (PyTorch Datasets, Sequence parsing)
- `src/03_model_backbone.py` (Transformer/GNN embeddings)
- `src/04_coordinate_head.py` (SE(3) refinement, coordinate projection)
- `src/05_training_loop.py` (Loss functions, model fitting)
- `src/06_inference_submission.py` (Generating 5 coordinate states per sequence, `submission.csv`)

## Execution Rules
1. Never mix concerns. If we are fixing a tensor shape mismatch, we modify `03_model_backbone.py` only.
2. The user will copy the specific `src/` file into their live connection to verify correctness.
3. If an error surfaces, the user provides the traceback, and we modify the EXACT numbered script.
4. Old or unneeded scratch files must be strictly deleted to avoid codebase rot.
