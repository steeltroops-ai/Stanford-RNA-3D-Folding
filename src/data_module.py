import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class RNADataset(Dataset):
    """
    Standard PyTorch Dataset for RNA 3D Folding sequences and coordinates.
    Reads sequence data and aligns it with 3D coordinate targets.
    """
    def __init__(self, sequences_csv, labels_csv=None, max_seq_len=200):
        super().__init__()
        self.sequences_df = pd.read_csv(sequences_csv)
        self.labels_df = pd.read_csv(labels_csv) if labels_csv else None
        self.max_seq_len = max_seq_len
        
        # Tokenizer mapping (A, C, G, U, Unknown)
        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
        
        # If labels provided, group coordinates by target_id
        if self.labels_df is not None:
            # target_id usually derived from ID column: e.g., '8ZNQ' out of '8ZNQ_1'
            # Or use a grouping mechanism depending on provided dataset format
            pass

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
            'sequence': seq_tensor
        }

        # If training mode, return target coordinates
        if self.labels_df is not None:
            # Optimization: Extract sequence corresponding coordinates x_1, y_1, z_1
            # (placeholder logic for returning shape [seq_len, 3])
            coords = torch.zeros((len(sequence), 3), dtype=torch.float32)
            out['coordinates'] = coords
            
        return out

def get_dataloaders(data_dir='data/', batch_size=4):
    """
    Builds train and validation DataLoaders.
    """
    train_seqs = os.path.join(data_dir, 'train_sequences.csv')
    train_labels = os.path.join(data_dir, 'train_labels.csv')
    
    val_seqs = os.path.join(data_dir, 'validation_sequences.csv')
    val_labels = os.path.join(data_dir, 'validation_labels.csv')
    
    train_dataset = RNADataset(train_seqs, train_labels) if os.path.exists(train_seqs) else None
    val_dataset = RNADataset(val_seqs, val_labels) if os.path.exists(val_seqs) else None
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) if train_dataset else None
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset else None
    
    return train_loader, val_loader
