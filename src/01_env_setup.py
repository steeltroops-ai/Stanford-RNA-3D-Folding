import os
import numpy as np
import pandas as pd

# ============================================================
# CELL 1: ENVIRONMENT DETECTION + DATA PATH RESOLUTION
# ============================================================
# Priority:
#   1. Kaggle native kernel  -- data is already mounted, no auth needed
#   2. Colab                 -- read KAGGLE_USERNAME/KEY from Colab Secrets
#   3. Local dev             -- read from environment variables or data/ dir
#
# This cell sets ONE global: stanford_rna_3d_folding_2_path
# All subsequent cells use this path to locate CSVs and PDB files.
# ============================================================

# --- Kaggle Native Detection (most common case for competition submission) ---
# When running as a Kaggle notebook, the dataset is mounted read-only.
# No credentials, no download, no disk cost.
_KAGGLE_MOUNTS = [
    '/kaggle/input/stanford-rna-3d-folding-2',
    '/kaggle/input/competitions/stanford-rna-3d-folding-2',
]

_kaggle_path = next((p for p in _KAGGLE_MOUNTS if os.path.isdir(p)), None)

if _kaggle_path:
    stanford_rna_3d_folding_2_path = _kaggle_path
    print(f"Kaggle kernel detected.")
    print(f"Data path: {stanford_rna_3d_folding_2_path}")

else:
    # --- Colab / Local Fallback: selective CSV download via kagglehub ---
    # On Colab: set KAGGLE_USERNAME and KAGGLE_KEY in Colab Secrets (Notebook settings > Secrets).
    # On local: set them as shell env vars before launching Jupyter.
    # The full dataset is 310 GB -- only download the CSVs needed for training.

    _username = None
    _api_key  = None

    # Try Colab Secrets first
    try:
        from google.colab import userdata
        _username = userdata.get('KAGGLE_USERNAME')
        _api_key  = userdata.get('KAGGLE_KEY')
        print("Colab Secrets detected.")
    except ImportError:
        pass

    # Fall back to shell environment variables
    if not _username:
        _username = os.environ.get('KAGGLE_USERNAME')
        _api_key  = os.environ.get('KAGGLE_KEY')

    if _username and _api_key:
        os.environ['KAGGLE_USERNAME'] = _username
        os.environ['KAGGLE_KEY']      = _api_key

        try:
            import kagglehub
            kagglehub.login()

            _csv_files = [
                'train_sequences.csv',
                'train_labels.csv',
                'validation_sequences.csv',
                'validation_labels.csv',
                'test_sequences.csv',
                'sample_submission.csv',
            ]
            os.makedirs('data', exist_ok=True)
            stanford_rna_3d_folding_2_path = os.path.abspath('data')

            import shutil
            for f in _csv_files:
                dest = os.path.join(stanford_rna_3d_folding_2_path, f)
                if os.path.exists(dest):
                    print(f"  [cached] {f}")
                    continue
                try:
                    src = kagglehub.competition_download('stanford-rna-3d-folding-2', path=f)
                    shutil.copy2(src, dest)
                    print(f"  [downloaded] {f}")
                except Exception as e:
                    print(f"  [warn] Could not fetch {f}: {e}")

            print(f"Data staged at: {stanford_rna_3d_folding_2_path}")

        except Exception as e:
            print(f"kagglehub error: {e}")
            stanford_rna_3d_folding_2_path = 'data/'

    else:
        # No credentials found -- use local data/ directory
        stanford_rna_3d_folding_2_path = 'data/'
        print("No Kaggle credentials found.")
        print("On Colab:  add KAGGLE_USERNAME and KAGGLE_KEY to Colab Secrets.")
        print("On local:  export KAGGLE_USERNAME=... KAGGLE_KEY=... in your shell.")
        print(f"Defaulting to local: {stanford_rna_3d_folding_2_path}")

print(f"\nglobal set: stanford_rna_3d_folding_2_path = '{stanford_rna_3d_folding_2_path}'")
