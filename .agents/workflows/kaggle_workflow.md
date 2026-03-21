---
description: Pipeline for creating, updating, and submitting Kaggle Notebooks synchronized with Google Colab.
---

# KAGGLE COLAB TRAINING WORKFLOW

## Overview
This workflow defines the specific steps and constraints required to structure out the Kaggle entry. Because the competition requires a strict notebook file (`submission.csv` via internet-less execution), we manage logical modules via Python files and compile them into a Kaggle Notebook programmatically.

## Step 1: Centralized Python Logic Update
- Modify code within the `src/` directory. 
- Implement all data preprocessing, modeling (AlphaFold3-like RNA transformers/equi-variant GNNs), and training loops in pure Python.
- Test logic locally. Write unit tests utilizing synthetic structural data verifying US-align coordinate generation logic.

## Step 2: Notebook Compilation
Run `generate_notebook.py`. 
This script reads the logic inside `src/` and converts it directly into code cells, prepending necessary installation blocks and data fetching blocks tailored for Kaggle and Colab.

```bash
python scripts/generate_notebook.py
```

## Step 3: Version Control Sync
Commit and push the python logic and updated notebook to GitHub/GitLab. The commit message must follow professional standards without AI semantics. Example: `feat: implement SE(3) transformer block for coordinate generation`.

```bash
git add .
git commit -m "feat: <concise technical description>"
git push ORIGIN MASTER
```

## Step 4: Remote Training (Google Colab)
- Open the synced repository notebook inside Google Colab using the Colab GitHub extension.
- Use Google Colab GPUs heavily for training the model using the preconfigured data fetching blocks in the notebook.
- Export trained model weights to W&B Model Registry or a linked HuggingFace dataset for Kaggle ingestion.

## Step 5: Inference & Submission (Kaggle)
- Pull the `.ipynb` file into Kaggle via GitHub integration.
- Ensure the internet toggle is set to `False`. The notebook must fetch pre-trained weights from an injected Kaggle dataset.
- The notebook will parse `test_sequences.csv` and generate `submission.csv` containing the final 5 predictions per sequence.
