import gc
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── collate ──────────────────────────────────────────────────────────────────

def dynamic_batch_collate(batch):
    """
    Pads variable-length RNA sequences within a batch to the batch-max length.
    Padding token index = 4 (unknown nucleotide slot in vocab).
    """
    sequences  = [item['sequence']    for item in batch]
    coord_list = [item['coordinates'] for item in batch]

    padded_seqs   = pad_sequence(sequences,  batch_first=True, padding_value=4)
    padded_coords = pad_sequence(coord_list, batch_first=True, padding_value=0.0)
    lengths       = torch.tensor([item['length'] for item in batch])
    ids           = [item['target_id'] for item in batch]

    return {
        'target_id':   ids,
        'sequence':    padded_seqs,
        'coordinates': padded_coords,
        'length':      lengths,
    }


# ── loss ─────────────────────────────────────────────────────────────────────

def calculate_surrogate_loss(predictions, targets, lengths):
    """
    SE(3)-invariant pairwise distance loss (dRMSD with Huber kernel).
    O(N^2) memory -- safe when sequences are capped at CPU_MAX_SEQ_LEN (150nt).
    """
    max_len    = predictions.size(1)
    batch_size = predictions.size(0)
    device     = predictions.device

    mask_1d = (
        torch.arange(max_len, device=device)
        .expand(batch_size, max_len) < lengths.unsqueeze(1).to(device)
    )
    nan_mask   = torch.isnan(targets).any(dim=-1)
    targets    = torch.nan_to_num(targets, nan=0.0)
    valid_mask = mask_1d & (~nan_mask)
    mask_2d    = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)

    pred_dist = torch.cdist(predictions, predictions, p=2.0)
    true_dist = torch.cdist(targets,     targets,     p=2.0)

    loss = nn.functional.smooth_l1_loss(
        pred_dist * mask_2d,
        true_dist * mask_2d,
        reduction='sum',
    )
    loss = loss / (mask_2d.sum() + 1e-8)

    # Clamp to prevent outlier batches (huge coordinate ranges) from
    # destabilizing gradients. Empirically, stable training stays < 50.
    return torch.clamp(loss, max=50.0)


# ── scheduler ────────────────────────────────────────────────────────────────

class WarmupCosineScheduler:
    """
    Linear warmup for `warmup_steps` batch steps, then a SINGLE cosine
    decay curve over the remaining steps to `eta_min`.

    T_max is in STEPS (not epochs) so the cosine completes exactly one
    half-period over the entire post-warmup training run.
    """
    def __init__(self, optimizer, warmup_steps, total_epochs, batches_per_epoch, eta_min=1e-5):
        self.optimizer       = optimizer
        self.warmup_steps    = warmup_steps
        self.base_lr         = optimizer.param_groups[0]['lr']
        self.eta_min         = eta_min
        self.current_step    = 0
        self.warmup_done     = False
        self._step_per_batch = True

        # T_max = remaining steps AFTER warmup. One smooth decay, no oscillation.
        total_steps = total_epochs * batches_per_epoch
        cosine_steps = max(total_steps - warmup_steps, 1)
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=eta_min,
        )

    def step(self):
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            factor = self.current_step / max(self.warmup_steps, 1)
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.base_lr * factor
        else:
            if not self.warmup_done:
                self.warmup_done = True
                for pg in self.optimizer.param_groups:
                    pg['lr'] = self.base_lr
            self.cosine.step()

    def get_last_lr(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]


# ── train epoch ──────────────────────────────────────────────────────────────

def execute_epoch(model, dataloader, optimizer, scheduler=None, device='cpu'):
    model.train()
    total_loss   = 0.0
    batch_losses = []

    for step, batch in enumerate(dataloader):
        seq     = batch['sequence'].to(device)
        targets = batch['coordinates'].to(device)
        lengths = batch['length']

        pad_mask = (seq == 4)
        optimizer.zero_grad(set_to_none=True)

        preds = model(seq, src_key_padding_mask=pad_mask)
        loss  = calculate_surrogate_loss(preds, targets, lengths)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if scheduler is not None and getattr(scheduler, '_step_per_batch', False):
            scheduler.step()

        current_loss = loss.item()
        total_loss  += current_loss
        batch_losses.append(current_loss)

        if step % max(1, len(dataloader) // 4) == 0:
            print(f"  -> Batch [{step}/{len(dataloader)}] | Loss: {current_loss:.4f}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return total_loss / len(dataloader), batch_losses


# ── dashboard ─────────────────────────────────────────────────────────────────

def render_training_dashboard(epoch_losses, all_batch_losses, lr_history, elapsed_times, epochs):
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("RNA 3D Folding -- Training Dashboard", fontweight='bold', fontsize=14)
    gs  = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(range(1, len(epoch_losses) + 1), epoch_losses,
             marker='o', color='#e74c3c', linewidth=2, markersize=5)
    ax1.set_title("Epoch Loss Convergence", fontweight='bold')
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Avg dRMSD Loss")
    ax1.grid(True, linestyle='--', alpha=0.4)
    if len(epoch_losses) > 1:
        pct = (epoch_losses[0] - epoch_losses[-1]) / epoch_losses[0] * 100
        ax1.annotate(f"{pct:.1f}% reduction", xy=(len(epoch_losses), epoch_losses[-1]),
                     fontsize=9, color='#2ecc71', fontweight='bold')

    ax2  = fig.add_subplot(gs[0, 1])
    flat = [v for bl in all_batch_losses for v in bl]
    ax2.plot(flat, color='#3498db', linewidth=0.8, alpha=0.6)
    if len(flat) > 5:
        w  = max(3, len(flat) // 10)
        sm = [sum(flat[max(0, i-w):i+1]) / min(i+1, w+1) for i in range(len(flat))]
        ax2.plot(sm, color='#e74c3c', linewidth=2, label='Rolling avg')
        ax2.legend(fontsize=8)
    ax2.set_title("Per-Batch Loss", fontweight='bold')
    ax2.set_xlabel("Global Step"); ax2.set_ylabel("dRMSD Loss")
    ax2.grid(True, linestyle='--', alpha=0.4)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(range(1, len(lr_history)+1), lr_history,
             color='#9b59b6', linewidth=2, marker='s', markersize=4)
    ax3.set_title("Learning Rate Schedule", fontweight='bold')
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("LR")
    ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    ax3.grid(True, linestyle='--', alpha=0.4)

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.bar(range(1, len(elapsed_times)+1), elapsed_times, color='#1abc9c', alpha=0.8)
    ax4.set_title("Time per Epoch (s)", fontweight='bold')
    ax4.set_xlabel("Epoch"); ax4.set_ylabel("Seconds")
    ax4.grid(True, linestyle='--', alpha=0.4)
    if elapsed_times:
        avg = sum(elapsed_times) / len(elapsed_times)
        rem = avg * (epochs - len(elapsed_times))
        ax4.annotate(f"Avg: {avg:.1f}s | ETA: {rem:.0f}s",
                     xy=(0.5, 0.95), xycoords='axes fraction',
                     fontsize=9, ha='center', va='top', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Training Engine Initialized.")
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")

        if global_train_dataset is None:
            raise RuntimeError("global_train_dataset is None. Run the Data Pipeline cell first.")

        # Device-adaptive config (sequences capped at 150nt on CPU in Cell 2)
        if device.type == 'cuda':
            subset_size = min(512, len(global_train_dataset))
            batch_size  = 8
            epochs      = 25
            initial_lr  = 1e-3
        else:
            subset_size = min(64, len(global_train_dataset))
            batch_size  = 4
            epochs      = 10
            initial_lr  = 5e-4

        prototype_subset = torch.utils.data.Subset(
            global_train_dataset, range(subset_size)
        )
        train_loader = DataLoader(
            prototype_subset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=dynamic_batch_collate,
            num_workers=0,
            pin_memory=False,
        )

        print(f"\nConfig: {device.type.upper()} | subset={subset_size} | "
              f"batch={batch_size} | epochs={epochs} | lr={initial_lr}")
        print(f"Batches per epoch: {len(train_loader)}")

        # build_model() from Cell 3 picks CPU-safe or GPU-full config
        global_model = build_model(device.type).to(device)

        optimizer    = torch.optim.AdamW(global_model.parameters(), lr=initial_lr, weight_decay=1e-4)
        warmup_steps = len(train_loader) * 2
        scheduler    = WarmupCosineScheduler(
            optimizer,
            warmup_steps=warmup_steps,
            total_epochs=epochs,
            batches_per_epoch=len(train_loader),
            eta_min=1e-5,
        )

        epoch_losses     = []
        all_batch_losses = []
        lr_history       = []
        elapsed_times    = []
        best_loss        = float('inf')
        best_epoch       = 1

        print(f"\nStarting {epochs}-epoch run...")
        print("=" * 60)

        for epoch in range(1, epochs + 1):
            t0         = time.time()
            current_lr = optimizer.param_groups[0]['lr']
            print(f"\n--- EPOCH {epoch}/{epochs} | LR: {current_lr:.2e} ---")

            avg_loss, batch_losses = execute_epoch(
                global_model, train_loader, optimizer, scheduler, device=str(device)
            )

            elapsed = time.time() - t0
            epoch_losses.append(avg_loss)
            all_batch_losses.append(batch_losses)
            lr_history.append(current_lr)
            elapsed_times.append(elapsed)

            if avg_loss < best_loss:
                best_loss  = avg_loss
                best_epoch = epoch

            print(f"Epoch {epoch} | Loss: {avg_loss:.4f} | Best: {best_loss:.4f} (ep {best_epoch}) | {elapsed:.1f}s")

        render_training_dashboard(epoch_losses, all_batch_losses, lr_history, elapsed_times, epochs)
        print("=" * 60)
        print(f"Training complete. Best loss: {best_loss:.4f} at epoch {best_epoch}.")
        print("global_model is ready in memory for inference cells.")

    except NameError as e:
        print(f"CRITICAL: {e}")
        print("Run Data Pipeline (Cell 2) and Model Backbone (Cell 3) first.")
    except RuntimeError as e:
        print(f"CRITICAL: {e}")
