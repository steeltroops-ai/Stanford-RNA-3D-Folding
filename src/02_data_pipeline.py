import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class RNA3DDataset(Dataset):
    """
    Standard PyTorch Dataset for RNA 3D Folding sequences and coordinates.
    Parses the target_id, sequences, and prepares tensor representation.
    """
    def __init__(self, sequences_csv, labels_csv=None, max_seq_len=200):
        super().__init__()
        self.sequences_df = pd.read_csv(sequences_csv)
        self.labels_df = pd.read_csv(labels_csv) if labels_csv else None
        self.max_seq_len = max_seq_len
        
        # Mapping base pairs to int (A=0, C=1, G=2, U=3, Unk=4)
        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'U': 3}

    def __len__(self):
        return len(self.sequences_df)

    def __getitem__(self, idx):
        row = self.sequences_df.iloc[idx]
        target_id = row['target_id']
        sequence = row['sequence']
        
        # Convert sequence to int tensor
        seq_tensor = torch.tensor([self.vocab.get(c, 4) for c in sequence], dtype=torch.long)
        
        out = {
            'target_id': target_id,
            'sequence': seq_tensor,
            'sequence_str': sequence,
            'length': len(sequence)
        }

        # If training mode, return target coordinates
        if self.labels_df is not None:
            # TODO: parse specific coordinates matching this target_id from the labels_df
            coords = torch.zeros((len(sequence), 3), dtype=torch.float32)
            out['coordinates'] = coords
            
        return out

def test_data_pipeline(data_path="data/"):
    train_seqs = os.path.join(data_path, 'train_sequences.csv')
    
    if os.path.exists(train_seqs):
        dataset = RNA3DDataset(train_seqs)
        sample = dataset[0]
        print(f"Dataset Size: {len(dataset)}")
        print(f"Sample 0 ID: {sample['target_id']}")
        print(f"Sample 0 Seq Length: {sample['length']}")
    else:
        print(f"Data not found at {train_seqs}. Download needed.")

if __name__ == '__main__':
    # During iterative notebook testing, ensure path points to kagglehub cache or local
    path_var = 'stanford_rna_3d_folding_2_path'
    test_data_pipeline(Path) if path_var in locals() else test_data_pipeline()
