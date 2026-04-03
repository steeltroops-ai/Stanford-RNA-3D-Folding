import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# Hard cap: sequences longer than this are truncated BEFORE entering tensors.
# At seq_len=150, PairwiseOuterProduct = batch*150*150*32*4 bytes = ~54MB/batch. Safe on CPU.
# On GPU this can be raised to 512+.
CPU_MAX_SEQ_LEN = 150
GPU_MAX_SEQ_LEN = 512

class RNA3DDataset(Dataset):
    """
    PyTorch Dataset for RNA 3D Folding.
    Sequences are truncated to max_seq_len to prevent OOM in the
    PairwiseOuterProduct (O(N^2) memory) and dRMSD loss (O(N^2) cdist).
    """
    def __init__(self, sequences_csv, labels_csv=None, max_seq_len=CPU_MAX_SEQ_LEN):
        super().__init__()
        self.sequences_df = pd.read_csv(sequences_csv)
        self.labels_dict = None
        self.max_seq_len = max_seq_len

        if labels_csv and os.path.exists(labels_csv):
            print("Loading ground truth coordinates from train_labels.csv...")
            lbl_df = pd.read_csv(labels_csv, low_memory=False)
            lbl_df['target_id'] = lbl_df['ID'].apply(lambda x: str(x).split('_')[0])
            self.labels_dict = {
                t_id: group.sort_values(by='resid')
                for t_id, group in lbl_df.groupby('target_id')
            }
            print(f"Loaded coordinates for {len(self.labels_dict)} RNA targets.")

        self.vocab = {'A': 0, 'C': 1, 'G': 2, 'U': 3}

    def __len__(self):
        return len(self.sequences_df)

    def __getitem__(self, idx):
        row = self.sequences_df.iloc[idx]
        target_id = row['target_id']
        sequence = str(row['sequence'])

        # CRITICAL: truncate to max_seq_len BEFORE creating any tensors.
        # This is the primary OOM prevention gate.
        if len(sequence) > self.max_seq_len:
            sequence = sequence[:self.max_seq_len]

        seq_len = len(sequence)
        seq_tensor = torch.tensor(
            [self.vocab.get(c, 4) for c in sequence], dtype=torch.long
        )

        out = {
            'target_id': target_id,
            'sequence':  seq_tensor,
            'length':    seq_len,
        }

        if self.labels_dict is not None and target_id in self.labels_dict:
            pdb_data = self.labels_dict[target_id]
            coords = torch.zeros((seq_len, 3), dtype=torch.float32)

            x_vals = pdb_data['x_1'].values
            y_vals = pdb_data['y_1'].values
            z_vals = pdb_data['z_1'].values
            resids = pdb_data['resid'].values

            for i, r_id in enumerate(resids):
                idx_0 = int(r_id) - 1  # 1-indexed -> 0-indexed
                if 0 <= idx_0 < seq_len:
                    coords[idx_0, 0] = float(x_vals[i])
                    coords[idx_0, 1] = float(y_vals[i])
                    coords[idx_0, 2] = float(z_vals[i])

            out['coordinates'] = coords
        else:
            out['coordinates'] = torch.zeros((seq_len, 3), dtype=torch.float32)

        return out


def test_data_pipeline(data_path, max_seq_len=CPU_MAX_SEQ_LEN):
    print(f"Connecting Data Pipeline to: {data_path}")
    train_seqs   = os.path.join(data_path, 'train_sequences.csv')
    train_labels = os.path.join(data_path, 'train_labels.csv')

    if not os.path.exists(train_seqs):
        print(f"Data not found at {train_seqs}.")
        return None

    lbl_path = train_labels if os.path.exists(train_labels) else None
    dataset = RNA3DDataset(train_seqs, labels_csv=lbl_path, max_seq_len=max_seq_len)

    sample = dataset[0]
    print(f"\nDataset size      : {len(dataset):,} sequences")
    print(f"Max seq len cap   : {max_seq_len} nt")
    print(f"Sample ID         : {sample['target_id']}")
    print(f"Sample seq length : {sample['length']}")
    coords_sum = sample['coordinates'].sum().item()
    print(f"Coordinate sum    : {coords_sum:.2f} (0.0 = coordinates not loaded)")
    return dataset


if __name__ == '__main__':
    import torch

    if 'stanford_rna_3d_folding_2_path' in globals():
        test_path = globals()['stanford_rna_3d_folding_2_path']
    elif os.path.exists('/kaggle/input/competitions/stanford-rna-3d-folding-2'):
        test_path = '/kaggle/input/competitions/stanford-rna-3d-folding-2'
    elif os.path.exists('/kaggle/input/stanford-rna-3d-folding-2'):
        test_path = '/kaggle/input/stanford-rna-3d-folding-2'
    else:
        test_path = 'data/'

    # Use GPU seq cap if available, CPU cap otherwise
    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_cap    = GPU_MAX_SEQ_LEN if device.type == 'cuda' else CPU_MAX_SEQ_LEN

    global_train_dataset = test_data_pipeline(test_path, max_seq_len=seq_cap)
