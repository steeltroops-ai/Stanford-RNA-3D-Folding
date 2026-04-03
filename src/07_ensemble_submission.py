import os
import gc
import numpy as np
import pandas as pd
import torch

# ============================================================
# CELL 7: ENSEMBLE SUBMISSION (SINGLE SUBMISSION CELL)
# ============================================================
# This is the ONLY submission cell in the pipeline.
# Priority: template > RhoFold+ > trained model > zeros
# Output: submission.csv (17 columns, 1 row per residue)
# ============================================================


def _jitter(coords, sigma=0.3):
    """Gaussian noise for conformational diversity."""
    return coords + np.random.normal(0, sigma, coords.shape).astype(np.float32)


def _model_coords(sequence, model, device, vocab):
    """Single stochastic forward pass through trained Transformer."""
    tokens = torch.tensor(
        [vocab.get(c, 4) for c in sequence], dtype=torch.long
    ).unsqueeze(0).to(device)
    model.train()
    with torch.no_grad():
        out = model(tokens).squeeze(0).detach().cpu().numpy()
    return out.astype(np.float32)


def _write_submission_csv(structures_by_target, test_df, output_path):
    """
    Writes the Kaggle submission CSV from per-target structure arrays.

    Format: 17 columns, one row per residue:
        ID, resname, resid, x_1,y_1,z_1, ..., x_5,y_5,z_5
    """
    rows = []
    for _, row in test_df.iterrows():
        target_id = str(row['target_id'])
        sequence  = str(row['sequence'])
        seq_len   = len(sequence)

        structs = structures_by_target.get(target_id, [])
        while len(structs) < 5:
            structs.append(structs[-1] if structs else np.zeros((seq_len, 3), dtype=np.float32))
        structs = structs[:5]

        for res_idx in range(seq_len):
            resid   = res_idx + 1
            row_id  = f"{target_id}_{resid}"
            resname = sequence[res_idx] if sequence[res_idx] in ('A', 'C', 'G', 'U') else 'N'

            rdata = {'ID': row_id, 'resname': resname, 'resid': resid}
            for si, sc in enumerate(structs, start=1):
                x = float(sc[res_idx, 0]) if res_idx < sc.shape[0] else 0.0
                y = float(sc[res_idx, 1]) if res_idx < sc.shape[0] else 0.0
                z = float(sc[res_idx, 2]) if res_idx < sc.shape[0] else 0.0
                rdata[f'x_{si}'] = round(max(-999.999, min(9999.999, x)), 3)
                rdata[f'y_{si}'] = round(max(-999.999, min(9999.999, y)), 3)
                rdata[f'z_{si}'] = round(max(-999.999, min(9999.999, z)), 3)
            rows.append(rdata)

    coord_cols = [f'{ax}_{i}' for i in range(1, 6) for ax in ('x', 'y', 'z')]
    col_order  = ['ID', 'resname', 'resid'] + coord_cols
    sub_df = pd.DataFrame(rows, columns=col_order)
    sub_df.to_csv(output_path, index=False)
    return sub_df


def generate_ensemble_submission(
    test_csv,
    output_path='submission.csv',
    device='cpu',
    model=None,
    fasta_index=None,
    pdb_rna_dir=None,
    rhofold_model=None,
    msa_dir=None,
):
    """
    Ensemble inference for all test sequences.

    Per-sequence slot assignment:
      1. Template coords (kmer + Smith-Waterman search of PDB_RNA): slots 1-3
      2. RhoFold+ inference with MSA covariance: slots 4-5
      3. Trained Transformer (dropout-activated stochastic): remaining slots
      4. Zeros if nothing else available (parseable, scores ~0)
    """
    if not os.path.exists(test_csv):
        print(f"CRITICAL: {test_csv} not found.")
        return

    test_df = pd.read_csv(test_csv)
    vocab   = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    total   = len(test_df)

    print(f"Ensemble inference: {total} test sequences")
    print(f"  Templates : {'enabled' if fasta_index else 'disabled'}")
    print(f"  RhoFold+  : {'enabled' if rhofold_model else 'disabled'}")
    print(f"  Model     : {'enabled' if model else 'disabled'}")
    print("=" * 60)

    structures_by_target = {}
    tmpl_n = rf_n = mdl_n = 0

    for seq_idx, row in test_df.iterrows():
        target_id = str(row['target_id'])
        sequence  = str(row['sequence'])
        seq_len   = len(sequence)
        structs   = []

        # -- Source 1: Template --
        if fasta_index is not None and pdb_rna_dir is not None:
            try:
                for tc in get_template_coords(sequence, target_id, fasta_index, pdb_rna_dir, top_k=3):
                    if tc.shape[0] == seq_len and len(structs) < 3:
                        structs.append(tc)
                        tmpl_n += 1
                        if len(structs) < 3:
                            structs.append(_jitter(tc))
            except Exception as e:
                print(f"  [tmpl err] {target_id}: {e}")

        # -- Source 2: RhoFold+ --
        if rhofold_model is not None and len(structs) < 5:
            try:
                for rc in get_rhofold_coords(sequence, target_id, msa_dir, rhofold_model,
                                             device=device, n_samples=(5 - len(structs))):
                    if rc is not None and rc.shape[0] == seq_len and len(structs) < 5:
                        structs.append(rc)
                        rf_n += 1
            except Exception as e:
                print(f"  [rf err] {target_id}: {e}")

        # -- Source 3: Transformer --
        if model is not None:
            while len(structs) < 5:
                try:
                    structs.append(_model_coords(sequence, model, device, vocab))
                    mdl_n += 1
                except Exception:
                    structs.append(np.zeros((seq_len, 3), dtype=np.float32))
                    mdl_n += 1
        else:
            while len(structs) < 5:
                structs.append(np.zeros((seq_len, 3), dtype=np.float32))

        structures_by_target[target_id] = structs[:5]

        if (seq_idx + 1) % 20 == 0 or (seq_idx + 1) == total:
            print(f"  [{seq_idx+1}/{total}] {target_id} len={seq_len}")

        if (seq_idx + 1) % 50 == 0:
            gc.collect()

    sub_df = _write_submission_csv(structures_by_target, test_df, output_path)

    print("\n" + "=" * 60)
    print(f"submission.csv written: {len(sub_df):,} rows x {len(sub_df.columns)} cols")
    print(f"Sources: template={tmpl_n} rhofold={rf_n} model={mdl_n}")
    print(sub_df.head(2).to_string())
    print("=" * 60)
    return sub_df


if __name__ == '__main__':
    print("Submission Pipeline (Cell 7) -- Single Output Cell")

    test_paths = [
        '/kaggle/input/competitions/stanford-rna-3d-folding-2/test_sequences.csv',
        '/kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv',
        'data/test_sequences.csv',
    ]
    test_csv = next((p for p in test_paths if os.path.exists(p)), 'data/test_sequences.csv')
    device   = 'cuda' if torch.cuda.is_available() else 'cpu'

    generate_ensemble_submission(
        test_csv=test_csv,
        output_path='submission.csv',
        device=device,
        model=globals().get('global_model', None),
        fasta_index=globals().get('global_fasta_index', None),
        pdb_rna_dir=globals().get('global_pdb_rna_dir', None),
        rhofold_model=globals().get('global_rhofold_model', None),
        msa_dir=globals().get('global_msa_dir', None),
    )

    print("Done. Submit this notebook on Kaggle.")
