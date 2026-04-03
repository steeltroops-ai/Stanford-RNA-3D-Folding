import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_explore_datasets(data_path):
    """
    Executes deep analytical mapping of the Stanford RNA Kaggle distributions.
    Extracts raw mathematical variance from sequences and experimental PDB topologies.
    """
    print(f"Executing EDA Protocol on structured database: {data_path}")
    
    seq_path = os.path.join(data_path, 'train_sequences.csv')
    labels_path = os.path.join(data_path, 'train_labels.csv')
    
    if not os.path.exists(seq_path):
        print(f"Critical Path Error: Sequence file missing at {seq_path}")
        return
        
    print("\n" + "="*45)
    print(" 1. SEQUENCES DATABASE ANALYSIS ")
    print("="*45)
    seq_df = pd.read_csv(seq_path)
    print(f"Total RNA Targets: {len(seq_df):,}")
    print(f"Columns Located  : {list(seq_df.columns)}")
    print(f"\nDataFrame Head Preview:\n{seq_df.head(2).to_string()}")
    
    # Mathematical character frequency analysis
    print("\nExecuting Nucleotide Frequency Mapping...")
    all_seqs = "".join(seq_df['sequence'].tolist())
    char_counts = pd.Series(list(all_seqs)).value_counts()
    
    # Rendering visual representation with native premium aesthetics
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.barplot(
        x=char_counts.index, 
        y=char_counts.values, 
        hue=char_counts.index, 
        palette='magma', 
        legend=False
    )
    plt.title("Nucleotide Elemental Probability Distribution", fontweight='bold', fontsize=14)
    plt.xlabel("Base Pair Type (Nucleotide Token)", fontsize=12, fontweight='bold')
    plt.ylabel("Absolute Occurrences", fontsize=12, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.show()
    
    if os.path.exists(labels_path):
        print("\n" + "="*45)
        print(" 2. GROUND TRUTH COORDINATES (PDB) ANALYSIS ")
        print("="*45)
        # Optimization: pandas will struggle with massive CSV sizes, stream purely the top 1000 dynamically.
        label_df = pd.read_csv(labels_path, nrows=1000) 
        print(f"Dataset successfully mapped.")
        print(f"Available Topological Labels:\n{list(label_df.columns[:15])}...")
        print(f"\nDataFrame Output (First 5 C1' Residues):\n{label_df.head(5).to_string()}")
    else:
        print("\nNOTE: train_labels.csv not found in current local dataset block. Skipping geometry EDA.")

if __name__ == '__main__':
    print("Initializing Exploratory Data Analysis (EDA) Core...")
    
    # Utilize universal Kaggle environment paths statically
    if 'stanford_rna_3d_folding_2_path' in globals():
        eda_test_path = globals()['stanford_rna_3d_folding_2_path']
    elif os.path.exists('/kaggle/input/competitions/stanford-rna-3d-folding-2'):
        eda_test_path = '/kaggle/input/competitions/stanford-rna-3d-folding-2'
    else:
        eda_test_path = 'data/'
        
    load_and_explore_datasets(eda_test_path)
