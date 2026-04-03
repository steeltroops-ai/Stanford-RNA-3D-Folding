import os
import numpy as np

# ============================================================
# MODULE 7: RHOFOLD+ INFERENCE WRAPPER
# ============================================================
# RhoFold+ is a pre-trained RNA 3D structure prediction model
# trained on RNA language model embeddings + MSA covariance.
# It is open-source (ml4bio/rhofold on HuggingFace) and runs
# fully offline once weights are cached -- legal for this competition.
#
# For sequences without strong PDB templates, RhoFold+ provides
# meaningful coordinate predictions from the sequence alone.
# With MSA input, performance improves significantly.
# ============================================================


def load_msa(msa_dir, target_id, max_seqs=128):
    """
    Loads the MSA for a given target from the competition-provided MSA/ folder.
    Returns a list of (header, sequence) tuples, capped at max_seqs.

    MSA files are named: {target_id}.MSA.fasta
    Each homolog line has gaps (-) for other chain positions.
    """
    if msa_dir is None:
        return []

    msa_path = os.path.join(msa_dir, f"{target_id}.MSA.fasta")
    if not os.path.exists(msa_path):
        return []

    sequences = []
    current_header = None
    current_seq = []

    with open(msa_path, 'r', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_header is not None:
                    sequences.append((current_header, ''.join(current_seq)))
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line.upper())

    if current_header is not None:
        sequences.append((current_header, ''.join(current_seq)))

    return sequences[:max_seqs]


def _try_load_rhofold():
    """
    Attempts to import and instantiate RhoFold+ from the rhofold package.
    Returns the model object or None if not available.

    Install notes (pre-downloaded in Cell 0):
        pip install rhofold  (requires torch, einops, ml-collections)

    Weights are auto-downloaded from HuggingFace on first run
    and cached locally -- no internet needed after that.
    """
    try:
        from rhofold.model.rhofold import RhoFold
        from rhofold.config import rhofold_config
        import torch

        print("Loading RhoFold+ weights (cached from HuggingFace)...")
        config = rhofold_config
        model = RhoFold(config)

        # Try loading from local cache first (Kaggle competition allows pre-cached weights)
        weight_candidates = [
            '/kaggle/input/rhofold-weights/rhofold_pretrained_model.pt',
            os.path.expanduser('~/.cache/rhofold/rhofold_pretrained_model.pt'),
            'weights/rhofold_pretrained_model.pt',
        ]
        weight_path = next((p for p in weight_candidates if os.path.exists(p)), None)

        if weight_path:
            state = torch.load(weight_path, map_location='cpu')
            model.load_state_dict(state['model'] if 'model' in state else state)
            print(f"RhoFold+ weights loaded from: {weight_path}")
        else:
            # Auto-download via HuggingFace hub (requires internet -- OK for Colab/local)
            from huggingface_hub import hf_hub_download
            weight_path = hf_hub_download(repo_id='ml4bio/rhofold', filename='pretrained.pt')
            state = torch.load(weight_path, map_location='cpu')
            model.load_state_dict(state['model'] if 'model' in state else state)
            print(f"RhoFold+ weights downloaded: {weight_path}")

        model.eval()
        return model

    except ImportError as e:
        print(f"RhoFold+ package not installed: {e}")
        print("  Install from source: pip install git+https://github.com/ml4bio/RhoFold.git")
        print("  Or on Kaggle: add 'rhofold' as a dataset with the pre-built package.")
        return None
    except Exception as e:
        print(f"RhoFold+ load failed: {e}")
        return None


def run_rhofold_inference(sequence, msa_sequences, rhofold_model, device='cpu'):
    """
    Runs a single RhoFold+ inference pass for one RNA sequence.
    Returns np.array of shape [seq_len, 3] (C1' atom coordinates).

    Args:
        sequence      : str, RNA sequence (ACGU)
        msa_sequences : list of (header, seq) tuples from load_msa()
        rhofold_model : loaded RhoFold model object
        device        : 'cpu' or 'cuda'
    """
    try:
        import torch
        from rhofold.utils import get_sequence_feature, get_msa_feature

        seq_len = len(sequence)

        # Build sequence features
        seq_feat = get_sequence_feature(sequence)
        seq_feat = {k: v.unsqueeze(0).to(device) for k, v in seq_feat.items()}

        # Build MSA features if available
        if msa_sequences:
            msa_seqs = [s for _, s in msa_sequences]
            msa_feat = get_msa_feature(sequence, msa_seqs)
            msa_feat = {k: v.unsqueeze(0).to(device) for k, v in msa_feat.items()}
        else:
            msa_feat = None

        rhofold_model = rhofold_model.to(device)

        with torch.no_grad():
            output = rhofold_model(
                tokens=seq_feat.get('tokens'),
                msa=msa_feat,
                **{k: v for k, v in seq_feat.items() if k != 'tokens'}
            )

        # Extract C1' coordinates from output
        # RhoFold outputs 'pred_dict' with key 'frames' or 'coords'
        if isinstance(output, dict):
            if 'coords' in output:
                coords = output['coords']  # [batch, seq_len, num_atoms, 3]
            elif 'final_atom_positions' in output:
                coords = output['final_atom_positions']
            else:
                # Fallback: grab first tensor-valued output
                coords = next(v for v in output.values() if hasattr(v, 'shape') and v.ndim >= 3)
        else:
            coords = output

        coords = coords.squeeze(0)  # remove batch dim

        # If multi-atom output, take C1' atom (index 0 in RNA convention)
        if coords.ndim == 3:
            coords = coords[:, 0, :]  # [seq_len, 3]

        return coords[:seq_len].cpu().numpy().astype(np.float32)

    except Exception as e:
        print(f"  RhoFold+ inference error: {e}")
        return None


def get_rhofold_coords(sequence, target_id, msa_dir, rhofold_model, device='cpu', n_samples=2):
    """
    Generates n_samples coordinate arrays for one sequence using RhoFold+.
    Returns list of np.array [seq_len, 3], empty list if inference fails.
    """
    if rhofold_model is None:
        return []

    msa_sequences = load_msa(msa_dir, target_id)
    if msa_sequences:
        print(f"  MSA loaded: {len(msa_sequences)} homologs for {target_id}")

    results = []
    for i in range(n_samples):
        coords = run_rhofold_inference(sequence, msa_sequences, rhofold_model, device)
        if coords is not None and coords.shape == (len(sequence), 3):
            # Add tiny Gaussian jitter for structural diversity across samples
            if i > 0:
                coords = coords + np.random.normal(0, 0.2, coords.shape).astype(np.float32)
            results.append(coords)

    return results


def locate_msa_dir(data_path):
    """Finds the MSA directory. Checks all Kaggle mount variants + dynamic fallback."""
    candidates = [
        os.path.join(data_path, 'MSA'),
        '/kaggle/input/stanford-rna-3d-folding-2/MSA',
        '/kaggle/input/competitions/stanford-rna-3d-folding-2/MSA',
    ]
    msa_dir = next((p for p in candidates if os.path.isdir(p)), None)

    # Dynamic fallback
    if msa_dir is None and os.path.isdir('/kaggle/input'):
        for root, dirs, files in os.walk('/kaggle/input'):
            if os.path.basename(root) == 'MSA' and any(f.endswith('.MSA.fasta') for f in files[:10]):
                msa_dir = root
                break
            if len(root.split(os.sep)) > 7:
                dirs.clear()

    if msa_dir:
        print(f"MSA directory found: {msa_dir}")
    else:
        print("WARNING: MSA directory not found. Evolution features disabled.")
        print(f"  Checked: {candidates}")
    return msa_dir


if __name__ == '__main__':
    print("RhoFold+ Inference Wrapper (Module 7) -- Self-Test")

    # Resolve data path
    if 'stanford_rna_3d_folding_2_path' in globals():
        data_path = globals()['stanford_rna_3d_folding_2_path']
    elif os.path.exists('/kaggle/input/stanford-rna-3d-folding-2'):
        data_path = '/kaggle/input/stanford-rna-3d-folding-2'
    else:
        data_path = 'data/'

    global_msa_dir = locate_msa_dir(data_path)
    global_rhofold_model = _try_load_rhofold()

    if global_rhofold_model is not None:
        test_seq = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUC"
        print(f"\nRunning RhoFold+ test inference (len={len(test_seq)})...")
        coords_list = get_rhofold_coords(
            test_seq, 'TEST_001', global_msa_dir, global_rhofold_model
        )
        if coords_list:
            print(f"Inference success: {len(coords_list)} structures, shape={coords_list[0].shape}")
            print(f"Sample coords (residue 0): {coords_list[0][0]}")
        else:
            print("Inference returned no results.")
    else:
        print("\nRhoFold+ not available. Will fall back to model-based inference.")
        print("On Kaggle: add rhofold weights as a dataset and pip install rhofold.")
