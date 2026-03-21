import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
import os

def generate_notebook(output_path='colab_kaggle_notebook.ipynb'):
    """
    Programmatically generates a Jupyter Notebook ready for Google Colab/Kaggle.
    Extracts core logic from model_kernel.py to keep the main code in a standard Py file.
    """
    nb = new_notebook()

    # Introduction / Markdown
    nb.cells.append(new_markdown_cell(
"""# Stanford RNA 3D Folding Kaggle Competition
## This notebook is auto-generated from python source files.
**Do not modify code directly in the notebook unless testing. Update `src/model_kernel.py` and run `generate_notebook.py`.**"""
    ))

    # Environment Setup
    nb.cells.append(new_markdown_cell("## 1. Environment & Setup"))
    setup_code = """!pip install -q kaggle torch numpy pandas scipy torch-geometric
# If running in Colab, mount Google Drive or configure Kaggle API
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Colab Environment Detected")
    
    # Download Kaggle data
    import kagglehub
    path = kagglehub.competition_download('stanford-rna-3d-folding-2')
    print("Path to dataset files:", path)
except ImportError:
    print("Local or Kaggle Environment Detected")"""
    nb.cells.append(new_code_cell(setup_code))

    # Import dependencies
    imports_code = """import os
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from tqdm.auto import tqdm

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")"""
    nb.cells.append(new_code_cell(imports_code))

    # Read Core Logic and Data Module
    nb.cells.append(new_markdown_cell("## 2. Core Model Architecture & Data Handling"))
    
    script_dir = os.path.dirname(__file__)
    data_mod_path = os.path.join(script_dir, 'data_module.py')
    kernel_path = os.path.join(script_dir, 'model_kernel.py')
    
    # Append Data Module
    if os.path.exists(data_mod_path):
        with open(data_mod_path, 'r', encoding='utf-8') as f:
            data_code = f.read()
        nb.cells.append(new_code_cell(f"# --- data_module.py ---\n{data_code}"))
        
    # Append Kernel Module
    if os.path.exists(kernel_path):
        with open(kernel_path, 'r', encoding='utf-8') as f:
            kernel_code = f.read()
        nb.cells.append(new_code_cell(f"# --- model_kernel.py ---\n{kernel_code}"))
    else:
        nb.cells.append(new_code_cell("# TODO: Define model_kernel.py in src/"))

    # Training / Inference Logic
    nb.cells.append(new_markdown_cell("## 3. Execution (Training & Inference)"))
    exec_code = """# Define inference loops to generate submission.csv
def generate_submission(model, test_csv_path, output_csv_path='submission.csv'):
    # TODO: Read test_sequences.csv, run through model
    # Output x, y, z for C1' atoms 5 times
    print(f"Writing {output_csv_path}...")
    pass

if __name__ == '__main__':
    # Initialize Model
    # model = RNAPredictor(...)
    # if IS_TRAINING_MODE:
    #     train(model)
    # else:
    #     generate_submission(model, 'test_sequences.csv')
    pass
"""
    nb.cells.append(new_code_cell(exec_code))

    # Write Notebook
    with open(output_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    
    print(f"[{output_path}] successfully generated.")

if __name__ == '__main__':
    generate_notebook('colab_kaggle_notebook.ipynb')
