import os
import kagglehub

# 1. Provide Colab Authentication Support automatically
try:
    from google.colab import userdata
    # Only override if secrets exist in Colab profile to prevent overwriting local ENVs
    try:
        os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME')
        os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
    except Exception:
        pass
except ImportError:
    pass

# Login skips interactive prompt if KAGGLE_USERNAME & KAGGLE_KEY are present
if 'KAGGLE_USERNAME' in os.environ and 'KAGGLE_KEY' in os.environ:
    kagglehub.login()
    print('Kaggle credentials detected. Commencing download...')
    # Using specific path resolution from the API to avoid re-downloading
    stanford_rna_3d_folding_2_path = kagglehub.competition_download('stanford-rna-3d-folding-2')
    print(f'Data source import complete: {stanford_rna_3d_folding_2_path}')
else:
    print('Warning: Kaggle credentials not found in environment.')
    print('If running in Colab, configure KAGGLE_USERNAME and KAGGLE_KEY in Secrets.')
    print('Skipping dataset download to prevent unauthenticated crash.')
    stanford_rna_3d_folding_2_path = 'data/'

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))
