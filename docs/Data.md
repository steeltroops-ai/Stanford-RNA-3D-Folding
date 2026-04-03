Dataset Description
In this competition you will predict five 3D structures for each RNA sequence.

Files
[train/validation/test]_sequences.csv - the target sequences of the RNA molecules.

target_id - (string) An arbitrary identifier. In train_sequences.csv, this is the id of the entry in the Protein Data Bank.
sequence - (string) The RNA sequence of all chains in the target, concatenated together according to stoichiometry
temporal_cutoff - (string) The date in yyyy-mm-dd format that the sequence was or will be published.
description - (string) Details of the origins of the sequence. For PDB entries, this is the entry title.
stoichiometry - (string) the chains used for the target. These take the form of {chain:number}, where chain corresponds to the author-defined chain in all_sequences, joined with a semicolon delimiter (;).
all_sequences - (string) FASTA-formatted sequences of all molecular chains present in the experimentally solved structure. May include multiple copies of the target RNA (look for the word "Chains" in the header) and/or partners like other RNAs or proteins or DNA. You don't need to make predictions for all these molecules, just the ones specified in stoichiometry which are concatenated in sequence. Can be parsed into a dictionary with extra/parse_fasta_py.py.
ligand_ids - (string) three-letter names in PDB chemical component dictionary of any small molecule ligands solved in the experimental structure, joined with a semicolon delimiter (;). You don't need to make predictions for these molecules.
ligand_SMILES - (string) SMILES strings giving chemical structures of any small molecule ligands solved in the experimental structure, joined with a semicolon delimiter (;).
[train/validation]_labels.csv - experimental structures.

ID - (string) that identifies the target_id and residue number, separated by _. Note: residue numbers use one-based indexing.
resname - (character) The RNA nucleotide ( A, C, G, or U) for the residue.
resid - (integer) residue number.
x_1,y_1,z_1,x_2,y_2,z_2,… - (float) Coordinates (in Angstroms) of the C1' atom for each experimental RNA structure. There is typically one structure for the RNA sequence, and train_labels.csv curates one structure for each training sequence. However, in some targets the experimental method has captured more than one conformation, and each will be used as a potential reference for scoring your predictions.
chain - (string) residue's chain ID. For the target there is one chain assigned to each unique sequence, potentially derived from author-assigned chain in PDB entry. Note: Multiple chains of the molecule can share the same chain if they have the same sequence.
copy - (integer) which chain copy (1,2, …) the residue is in. Greater than 1 if there are multiple copies of the same sequence in the structure.
sample_submission.csv

Same format as train_labels.csv but with five sets of coordinates for each of your five predicted structures (x_1,y_1,z_1,x_2,y_2,z_2,…x_5,y_5,z_5).
You must submit five sets of coordinates.
Note that x,y,z are clipped between -999.999 and 9999.999 before scoring, due to use of a legacy PDB format that has maximal 8 characters for coordinates.
chain and copy do not have to be provided.
MSA/

contains multiple sequence alignments in FASTA format for each target in train_sequences.csv and in validation_sequences.csv. Files are named {target_id}.MSA.fasta. During evaluation with hidden test sequences, your notebook will have access to these MSA files for the hidden test_sequences.csv.
For multi-chain targets, each homolog found for a given chain sequence is presented in a separate row with placeholders for other chain sequences provided as gaps (-).
The header for each homolog encodes the source of the sequence. A tag chain={chain} is appended. If multiple copies of the chain are present in the target, a tag copies={copy} is also appended. Tags are separated by | delimiter.
PDB_RNA/ contains 3D structural information available in the Protein Data Bank with

{PDB_id}.cif files for each RNA-containing entry
pdb_seqres_NA.fasta - sequences of all nucleic acid chains in the PDB in FASTA format.
pdb_release_dates_NA.csv - Entry ID and Release dates of the RNA-containing PDB entries in csv format.
extra/

parse_fasta_py.py - helper script with function parse_fasta(), which can take the all_sequences field of {train/test/validation}_sequences.csv and produce a dictionary of chain:sequence.
rna_metadata.csv - the data extracted from all RNA and RNA/DNA hybrid structures up to December 17,2025
README.md - description of the data in the rna_metadata.csv
Additional notes
train/validation split: The datasets were partitioned using a cluster-based temporal split to minimize homology between training and evaluation data. All chain sequences were clustered using MMseqs2 at a 30% identity level, and each cluster was assigned a temporal_cutoff based on its oldest member. Any cluster containing at least one entry released before May 29, 2025, was assigned to the training set. Only clusters where all members were released after May 29, 2025,the final submission date of the last Stanford RNA 3D Folding competition and up to December 17, 2025) were included in the validation set. This ensures that no structure in the validation set shares more than 30% sequence identity with any structure released prior to the training cutoff.

The sequences in the validation_sequences.csv (which is the same as test_sequences.csv publicly provided here) were further filtered to have composition of at least 40% RNA and unique sequences (up to sequence identity 90%).

The train_sequences.csv has not been filtered for sequence redundancy but contains only PDB entries that pass selection criteria. train_sequences.csv should have no overlap with validation_sequences.csv. Note that train_sequences.csv has been filtered, so it does not have all RNA targets in the PDB to date or all the cif files in PDB_RNA/.

The additional file extra/rna_metadata.csv contains data extracted from all RNA and RNA/DNA hybrid structures up to December 17,2025. The metadata description is included in extra/README.md. These metadata were used to filter the structures that were included in the {train,test,validation}_sequences.csv using the following criteria:

canonical ACGU residues or modified residues that can be mapped to canonical using either PDB chemical component dictionary or NAKB mapping
no undefined (N) residues and no T (for hybrid NA)
no more than 25% of residues that were modified / non-canonical
at least 50% residues reported in the sequence were modeled/observed
total adjusted structuredness (see extra/README.md) of all RNA chains is at least 20%
If any RNA chain in the PDB file didn't meet those criteria, the whole entry has been removed. Additionally the remaining entries were filtered to have at least 10 nt in all chains combined, and entries without resolved C1' atoms (for example P traces) were rejected. Targets in {test,validation}_sequences.csv were further filtered to contain only entries with at least 40% RNA composition and the redundancy was removed by selecting single entry based on MMseqs2 clustering at 90% identity level. The processing pipeline is available here: https://github.com/JaneliaSciComp/jrc-rna-structure-pipeline

Files
15319 files

Size
310.63 GB

Type
cif, fasta, csv + 2 others

License
Attribution 4.0 International (CC BY 4.0)

sample_submission.csv(452.62 kB)
get_app
fullscreen
chevron_right

Detail

Compact

Column

10 of 18 columns

keyboard_arrow_down

text_format
ID
sort

text_format
resname
sort

vpn_key
resid
sort

grid_3x3
x_1
sort

grid_3x3
y_1
sort

grid_3x3
z_1
sort

grid_3x3
x_2
sort

grid_3x3
y_2
sort

grid_3x3
z_2
sort

grid_3x3
x_3
sort
9762

unique values
G
28%
A
28%
Other (4292)
44%
Label	Count
1.00 - 464.90	4,578
464.90 - 928.80	940
928.80 - 1392.70	928
1392.70 - 1856.60	532
1856.60 - 2320.50	464
2320.50 - 2784.40	464
2784.40 - 3248.30	464
3248.30 - 3712.20	464
3712.20 - 4176.10	464
4176.10 - 4640.00	464
1
4640
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
Label	Count
0.00 - 0.00	9,762
0
0
8ZNQ_1
A
1
0
0
0
0
0
0
0
8ZNQ_2
C
2
0
0
0
0
0
0
0
8ZNQ_3
C
3
0
0
0
0
0
0
0
8ZNQ_4
G
4
0
0
0
0
0
0
0
8ZNQ_5
U
5
0
0
0
0
0
0
0
8ZNQ_6
G
6
0
0
0
0
0
0
0
8ZNQ_7
A
7
0
0
0
0
0
0
0
8ZNQ_8
C
8
0
0
0
0
0
0
0
8ZNQ_9
G
9
0
0
0
0
0
0
0
8ZNQ_10
G
10
0
0
0
0
0
0
0
8ZNQ_11
G
11
0
0
0
0
0
0
0
8ZNQ_12
C
12
0
0
0
0
0
0
0
8ZNQ_13
C
13
0
0
0
0
0
0
0
8ZNQ_14
U
14
0
0
0
0
0
0
0
8ZNQ_15
U
15
0
0
0
0
0
0
0
8ZNQ_16
U
16
0
0
0
0
0
0
0
8ZNQ_17
U
17
0
0
0
0
0
0
0
8ZNQ_18
G
18
0
0
0
0
0
0
0
8ZNQ_19
G
19
0
0
0
0
0
0
0
8ZNQ_20
C
20
0
0
0
0
0
0
0
8ZNQ_21
U
21
0
0
0
0
0
0
0
8ZNQ_22
A
22
0
0
0
0
0
0
0
8ZNQ_23
U
23
0
0
0
0
0
0
0
8ZNQ_24
A
24
0
0
0
0
0
0
0
8ZNQ_25
C
25
0
0
0
0
0
0
0
8ZNQ_26
G
26
0
0
0
0
0
0
0
8ZNQ_27
C
27
0
0
0
0
0
0
0
8ZNQ_28
G
28
0
0
0
0
0
0
0
8ZNQ_29
G
29
0
0
0
0
0
0
0
8ZNQ_30
U
30
0
0
0
0
0
0
0
9CFN_1
A
1
0
0
0
0
0
0
0
9CFN_2
A
2
0
0
0
0
0
0
0
9CFN_3
G
3
0
0
0
0
0
0
0
9CFN_4
U
4
0
0
0
0
0
0
0
9CFN_5
A
5
0
0
0
0
0
0
0
9CFN_6
C
6
0
0
0
0
0
0
0
9CFN_7
C
7
0
0
0
0
0
0
0
9CFN_8
C
8
0
0
0
0
0
0
0
9CFN_9
U
9
0
0
0
0
0
0
0
9CFN_10
C
10
0
0
0
0
0
0
0
9CFN_11
C
11
0
0
0
0
0
0
0
9CFN_12
A
12
0
0
0
0
0
0
0
9CFN_13
A
13
0
0
0
0
0
0
0
9CFN_14
G
14
0
0
0
0
0
0
0
9CFN_15
C
15
0
0
0
0
0
0
0
9CFN_16
C
16
0
0
0
0
0
0
0
9CFN_17
C
17
0
0
0
0
0
0
0
9CFN_18
U
18
0
0
0
0
0
0
0
9CFN_19
A
19
0
0
0
0
0
0
0
9CFN_20
C
20
0
0
0
0
0
0
0
Data Explorer
310.63 GB

arrow_right
folder
MSA

arrow_right
folder
PDB_RNA

arrow_right
folder
extra

calendar_view_week
sample_submission.csv

calendar_view_week
test_sequences.csv

calendar_view_week
train_labels.csv

calendar_view_week
train_sequences.csv

calendar_view_week
validation_labels.csv

calendar_view_week
validation_sequences.csv

Summary
arrow_right
folder
15.3k files

arrow_right
calendar_view_week
236 columns


get_app
Download All
Download using Kaggle CLI
navigate_next
minimize
kaggle competitions download -c stanford-rna-3d-folding-2
content_copy
help
Download using Kaggle CLI

Download using kagglehub
navigate_next
minimize
kagglehub.competition_download('stanford-rna-3d-folding-2')
content_copy
help
Download using kagglehub

text_snippet
Metadata
License
Attribution 4.0 International (CC BY 4.0)