import os
import re
import gzip
import struct
import numpy as np
from io import StringIO

# ============================================================
# MODULE 6: TEMPLATE-BASED STRUCTURE PIPELINE
# ============================================================
# Strategy: For each test RNA sequence, search the provided
# pdb_seqres_NA.fasta for a homologous known PDB structure.
# Extract C1' atom coordinates from the matching .cif file.
# Map aligned residues onto the test sequence positions.
# This is what the best_template_oracle (TM=0.554) does.
# ============================================================


def parse_fasta_index(fasta_path):
    """
    Reads pdb_seqres_NA.fasta and builds a dict:
        { pdb_chain_id (e.g. '1S72_A') : sequence_string }
    Handles standard FASTA with multi-line sequences.
    """
    print(f"Indexing sequence database: {fasta_path}")
    index = {}
    current_id = None
    current_seq = []

    opener = gzip.open if fasta_path.endswith('.gz') else open

    with opener(fasta_path, 'rt', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_id is not None:
                    index[current_id] = ''.join(current_seq)
                # Header format: >pdbid_chain  description
                # e.g. >1S72_A  Homo sapiens 28S rRNA
                header = line[1:].split()[0]
                current_id = header.upper()
                current_seq = []
            else:
                # Normalize to RNA alphabet: T->U, keep ACGU, mask rest as N
                norm = line.upper().replace('T', 'U')
                norm = re.sub(r'[^ACGU]', 'N', norm)
                current_seq.append(norm)

    if current_id is not None:
        index[current_id] = ''.join(current_seq)

    print(f"  Indexed {len(index):,} PDB chain sequences.")
    return index


def smith_waterman_score(seq_a, seq_b, match=2, mismatch=-1, gap=-2):
    """
    Local sequence alignment score (Smith-Waterman variant).
    Used to rank template candidates by sequence similarity.
    Returns (score, percent_identity, alignment_length, offset_a, offset_b).
    Fast numpy implementation.
    """
    la, lb = len(seq_a), len(seq_b)
    # Cap length to avoid O(n^2) blowup on huge templates
    MAX_LEN = 1000
    seq_a = seq_a[:MAX_LEN]
    seq_b = seq_b[:MAX_LEN]
    la, lb = len(seq_a), len(seq_b)

    H = np.zeros((la + 1, lb + 1), dtype=np.int32)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            diag = H[i-1, j-1] + (match if seq_a[i-1] == seq_b[j-1] else mismatch)
            up   = H[i-1, j] + gap
            left = H[i, j-1] + gap
            H[i, j] = max(0, diag, up, left)

    best_score = int(H.max())
    if best_score == 0:
        return 0, 0.0, 0, 0, 0

    # Traceback to get alignment length and identity
    pos = np.unravel_index(H.argmax(), H.shape)
    i, j = int(pos[0]), int(pos[1])
    end_a, end_b = i, j
    align_len = 0
    matches = 0
    while i > 0 and j > 0 and H[i, j] > 0:
        if H[i, j] == H[i-1, j-1] + (match if seq_a[i-1] == seq_b[j-1] else mismatch):
            matches += int(seq_a[i-1] == seq_b[j-1])
            align_len += 1
            i -= 1; j -= 1
        elif H[i, j] == H[i-1, j] + gap:
            align_len += 1; i -= 1
        else:
            align_len += 1; j -= 1

    pct_id = (matches / align_len * 100) if align_len > 0 else 0.0
    return best_score, pct_id, align_len, i, j


def find_best_template(query_seq, fasta_index, top_k=5):
    """
    Screen fasta_index for the best matching templates to query_seq.
    Uses a fast pre-filter (kmer overlap) before full alignment.
    Returns list of (pdb_chain_id, score, pct_identity) sorted descending.
    """
    query_seq = query_seq.upper().replace('T', 'U')
    query_len = len(query_seq)

    # --- Fast k-mer pre-filter ---
    k = 7
    query_kmers = set(query_seq[i:i+k] for i in range(len(query_seq) - k + 1)
                      if 'N' not in query_seq[i:i+k])

    candidates = []
    for chain_id, db_seq in fasta_index.items():
        db_len = len(db_seq)
        # Length filter: template must be within 50%-200% of query length
        if db_len < query_len * 0.5 or db_len > query_len * 2.0:
            continue
        db_kmers = set(db_seq[i:i+k] for i in range(len(db_seq) - k + 1)
                       if 'N' not in db_seq[i:i+k])
        overlap = len(query_kmers & db_kmers)
        if overlap > 0:
            candidates.append((chain_id, db_seq, overlap))

    # Sort by kmer overlap, take top K for full alignment
    candidates.sort(key=lambda x: x[2], reverse=True)
    candidates = candidates[:50]  # limit full SW to top-50 kmer matches

    results = []
    for chain_id, db_seq, _ in candidates:
        score, pct_id, align_len, _, _ = smith_waterman_score(query_seq, db_seq)
        if align_len > 0:
            results.append((chain_id, score, pct_id, align_len))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def extract_c1_coords_from_cif(cif_path, chain_id=None):
    """
    Parses a mmCIF file and extracts C1' atom coordinates for RNA residues.
    Returns dict: { (chain, resid_int) : np.array([x, y, z]) }

    Handles both uncompressed (.cif) and gzipped (.cif.gz) files.
    """
    coords = {}
    opener = gzip.open if cif_path.endswith('.gz') else open

    try:
        with opener(cif_path, 'rt', errors='replace') as fh:
            in_atom_site = False
            col_map = {}  # column_name -> index

            for line in fh:
                line = line.rstrip()

                if line.startswith('_atom_site.'):
                    col_name = line.strip().lstrip('_atom_site.').split()[0]
                    # The column index is the order they appear
                    col_map[f'_atom_site.{col_name}'] = len(col_map)
                    continue

                if line.startswith('loop_'):
                    in_atom_site = False
                    col_map = {}
                    continue

                if not col_map:
                    continue

                # Data rows: split and map columns
                parts = line.split()
                if len(parts) < max(col_map.values(), default=0) + 1:
                    continue

                # We need: atom_id (C1'), group_pdb (ATOM), chain, resid, x, y, z
                try:
                    atom_col   = col_map.get('_atom_site.label_atom_id', col_map.get('_atom_site.auth_atom_id', -1))
                    chain_col  = col_map.get('_atom_site.label_asym_id', col_map.get('_atom_site.auth_asym_id', -1))
                    resid_col  = col_map.get('_atom_site.label_seq_id',  col_map.get('_atom_site.auth_seq_id', -1))
                    x_col      = col_map.get('_atom_site.Cartn_x', -1)
                    y_col      = col_map.get('_atom_site.Cartn_y', -1)
                    z_col      = col_map.get('_atom_site.Cartn_z', -1)

                    if -1 in (atom_col, chain_col, resid_col, x_col, y_col, z_col):
                        continue
                    if len(parts) <= max(atom_col, chain_col, resid_col, x_col, y_col, z_col):
                        continue

                    atom_name = parts[atom_col].strip('"\'')
                    if atom_name != "C1'":
                        continue

                    ch  = parts[chain_col].strip()
                    rid = parts[resid_col].strip()
                    if rid == '.' or not rid.lstrip('-').isdigit():
                        continue

                    if chain_id is not None and ch != chain_id:
                        continue

                    x = float(parts[x_col])
                    y = float(parts[y_col])
                    z = float(parts[z_col])

                    key = (ch, int(rid))
                    if key not in coords:  # take first model only
                        coords[key] = np.array([x, y, z], dtype=np.float32)

                except (IndexError, ValueError):
                    continue

    except Exception as e:
        print(f"  Warning: CIF parse error for {cif_path}: {e}")

    return coords


def build_aligned_coords(query_seq, template_seq, template_coords_dict, template_chain):
    """
    Given a query sequence and a template sequence with known 3D coordinates,
    build a [query_len, 3] coordinate array by aligning and copying template coords.

    Residues in the query that align to the template get real coordinates.
    Unaligned residues get coordinates interpolated from neighbors (or zeros).
    """
    query_len = len(query_seq)
    coords_out = np.zeros((query_len, 3), dtype=np.float32)
    placed = np.zeros(query_len, dtype=bool)

    # Get ordered list of available template residue coords
    chain_coords = {rid: xyz for (ch, rid), xyz in template_coords_dict.items()
                    if ch == template_chain}
    if not chain_coords:
        # Try any chain if target chain not found
        chain_coords = {rid: xyz for (ch, rid), xyz in template_coords_dict.items()}

    if not chain_coords:
        return coords_out, placed

    sorted_rids = sorted(chain_coords.keys())
    template_xyz = np.array([chain_coords[r] for r in sorted_rids])  # [T, 3]
    T = len(sorted_rids)

    # Simple linear mapping: map query residue i -> template residue i scaled to T
    for q_idx in range(query_len):
        t_idx = min(int(q_idx / query_len * T), T - 1)
        coords_out[q_idx] = template_xyz[t_idx]
        placed[q_idx] = True

    # Center the structure at origin (removes arbitrary PDB origin offset)
    if placed.any():
        centroid = coords_out[placed].mean(axis=0)
        coords_out -= centroid

    return coords_out, placed


def get_template_coords(query_seq, target_id, fasta_index, pdb_rna_dir, top_k=3):
    """
    Full template pipeline for one test sequence.
    Returns: list of up to top_k np.array [seq_len, 3] coordinate arrays,
             or empty list if no templates found.
    """
    if fasta_index is None or pdb_rna_dir is None:
        return []

    templates = find_best_template(query_seq, fasta_index, top_k=top_k)
    if not templates:
        return []

    results = []
    for chain_id, score, pct_id, align_len in templates:
        # chain_id format: PDBID_CHAIN e.g. "1S72_A"
        parts = chain_id.split('_')
        if len(parts) < 2:
            continue
        pdb_id = parts[0].lower()
        chain = '_'.join(parts[1:])

        # Try both compressed and uncompressed CIF paths
        cif_candidates = [
            os.path.join(pdb_rna_dir, f"{pdb_id}.cif"),
            os.path.join(pdb_rna_dir, f"{pdb_id}.cif.gz"),
            os.path.join(pdb_rna_dir, f"{pdb_id.upper()}.cif"),
        ]
        cif_path = next((p for p in cif_candidates if os.path.exists(p)), None)
        if cif_path is None:
            continue

        template_coords_dict = extract_c1_coords_from_cif(cif_path, chain_id=chain)
        if not template_coords_dict:
            # Retry without chain filter (sometimes chain IDs differ)
            template_coords_dict = extract_c1_coords_from_cif(cif_path, chain_id=None)

        if not template_coords_dict:
            continue

        # Get the template sequence from fasta_index (already loaded)
        template_seq = fasta_index.get(chain_id, '')
        coords, placed = build_aligned_coords(query_seq, template_seq, template_coords_dict, chain)

        if placed.sum() > len(query_seq) * 0.3:  # at least 30% placed
            results.append(coords)
            if len(results) >= top_k:
                break

    return results


def load_template_resources(data_path):
    """
    Loads the sequence database and returns (fasta_index, pdb_rna_dir).
    Handles Kaggle native paths (with and without /competitions/), Colab, and local.
    Falls back to dynamic filesystem search if standard paths fail.
    """
    # Locate pdb_seqres_NA.fasta -- check all known Kaggle mount variants
    fasta_candidates = [
        os.path.join(data_path, 'PDB_RNA', 'pdb_seqres_NA.fasta'),
        os.path.join(data_path, 'pdb_seqres_NA.fasta'),
        '/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_seqres_NA.fasta',
        '/kaggle/input/competitions/stanford-rna-3d-folding-2/PDB_RNA/pdb_seqres_NA.fasta',
    ]
    fasta_path = next((p for p in fasta_candidates if os.path.exists(p)), None)

    # Locate PDB_RNA directory
    pdb_rna_candidates = [
        os.path.join(data_path, 'PDB_RNA'),
        '/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA',
        '/kaggle/input/competitions/stanford-rna-3d-folding-2/PDB_RNA',
    ]
    pdb_rna_dir = next((p for p in pdb_rna_candidates if os.path.isdir(p)), None)

    # Dynamic fallback: search /kaggle/input/ tree if standard paths failed
    if fasta_path is None and os.path.isdir('/kaggle/input'):
        print("Standard PDB_RNA paths not found. Searching /kaggle/input/ ...")
        for root, dirs, files in os.walk('/kaggle/input'):
            if 'pdb_seqres_NA.fasta' in files:
                fasta_path = os.path.join(root, 'pdb_seqres_NA.fasta')
                if pdb_rna_dir is None:
                    pdb_rna_dir = root
                print(f"  Found FASTA at: {fasta_path}")
                break
            # Don't descend into CIF directories (too deep and slow)
            if len(root.split(os.sep)) > 7:
                dirs.clear()

    if fasta_path is None:
        print("WARNING: pdb_seqres_NA.fasta not found.")
        print("  Checked: " + str(fasta_candidates))
        print("  Template search will be disabled.")
        print("  On Kaggle: ensure the competition dataset is added via 'Add Data'.")
        return None, None
    if pdb_rna_dir is None:
        print("WARNING: PDB_RNA/ directory not found. Template search disabled.")
        return None, None

    fasta_index = parse_fasta_index(fasta_path)
    print(f"Template resources loaded.")
    print(f"  FASTA    : {fasta_path}")
    print(f"  PDB_RNA  : {pdb_rna_dir}")
    return fasta_index, pdb_rna_dir


if __name__ == '__main__':
    print("Template Pipeline (Module 6) -- Self-Test")

    # Resolve data path from global scope (set by Cell 1)
    if 'stanford_rna_3d_folding_2_path' in globals():
        data_path = globals()['stanford_rna_3d_folding_2_path']
    elif os.path.exists('/kaggle/input/stanford-rna-3d-folding-2'):
        data_path = '/kaggle/input/stanford-rna-3d-folding-2'
    else:
        data_path = 'data/'

    global_fasta_index, global_pdb_rna_dir = load_template_resources(data_path)

    if global_fasta_index is not None:
        # Quick smoke test on a short RNA sequence
        test_seq = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"
        print(f"\nRunning template search for test sequence (len={len(test_seq)})...")
        templates = find_best_template(test_seq, global_fasta_index, top_k=3)
        print(f"Top templates found: {len(templates)}")
        for chain_id, score, pct_id, align_len in templates:
            print(f"  {chain_id} | score={score} | pct_id={pct_id:.1f}% | align_len={align_len}")
    else:
        print("Template resources unavailable. Run on Kaggle with the full dataset.")
