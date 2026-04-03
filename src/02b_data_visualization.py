import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import os

def visualize_sequence_lengths(dataset):
    """
    Plots the statistical distribution of RNA sequence lengths in the dataset.
    Helps isolate maximum sequence boundaries for padding/OOM estimation.
    """
    lengths = [len(row['sequence']) for _, row in dataset.sequences_df.iterrows()]
    plt.figure(figsize=(10, 5))
    sns.histplot(lengths, bins=50, kde=True, color='purple')
    plt.title("RNA Sequence Length Distribution (Train Set)")
    plt.xlabel("Sequence Length (Nucleotides)")
    plt.ylabel("Frequency")
    plt.show()

def visualize_3d_coordinates(coordinates, title="RNA 3D Backbone Projection (C1' Atoms)"):
    """
    Takes an [N, 3] tensor and renders it natively in 3D interactive space.
    If the tensor has batch dimensions, strip to [Seq_len, 3].
    """
    # Detach from GPU and convert to numpy
    if isinstance(coordinates, torch.Tensor):
        coords = coordinates.detach().cpu().numpy()
    else:
        coords = np.array(coordinates)
        
    if coords.ndim == 3:
        coords = coords[0] # Take first item in batch

    # Plot the structural chain using physical mechanics representations
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    
    fig = go.Figure(data=[go.Scatter3d(
        x=x, y=y, z=z,
        mode='lines+markers',
        marker=dict(size=4, color=np.arange(len(x)), colorscale='Viridis', opacity=0.8),
        line=dict(color='darkblue', width=2)
    )])
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X (Angstroms)',
            yaxis_title='Y (Angstroms)',
            zaxis_title='Z (Angstroms)'
        ),
        margin=dict(r=10, b=10, l=10, t=40)
    )
    fig.show()

if __name__ == '__main__':
    print("Data visualization suite activated.")
    
    # 1. Visualize Dataset Stats if loaded
    if 'global_train_dataset' in globals() and global_train_dataset is not None:
        print("Rendering Sequence Distribution Metrics...")
        visualize_sequence_lengths(global_train_dataset)
    else:
        print("Run Cell 2 first to instantiate 'global_train_dataset' for sequence distribution plots.")
        
    # 2. Visualize a Sample 3D Target Space (Baseline Topology)
    print("Rendering Mathematical 3D Baseline Test (Mock RNA Loop Topology)...")
    # Generates a pseudo-knot structure mathematically to verify plotly renderer
    t = torch.linspace(0, 4 * 3.14, 150)
    dummy_x = torch.cos(t) * t + torch.sin(3*t)
    dummy_y = torch.sin(t) * t + torch.cos(3*t)
    dummy_z = t * 2
    dummy_coords = torch.stack([dummy_x, dummy_y, dummy_z], dim=1)
    
    try:
        visualize_3d_coordinates(dummy_coords, title="INTJ Baseline: Mathematical Dummy RNA Chain")
    except Exception as e:
        print(f"Visualization render failed (likely missing Plotly backend). Error: {e}")
