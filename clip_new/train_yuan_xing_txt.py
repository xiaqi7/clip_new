#!/usr/bin/env python3
"""
clip_dual_kfold_like_magic_simple.py

- Uses both CLIP visual and text encoders for classification (image-text similarity)
- K-fold implemented using per-class fold subdirectories (make_samples_by_index)
- Single-stage joint training (visual + text) with simple AdamW optimizer
- FIXED: Reset model weights at the start of each fold to prevent data leakage.
- MODIFIED: Save weights of the best epoch per fold; average best weights across folds.
"""
import os
import argparse
import random
import copy
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import RandomErasing
import clip
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings

# -----------------------
# Args & Seed
# -----------------------
parser = argparse.ArgumentParser(description="CLIP dual-encoder K-fold (per-class folds) - similarity-based classification")
parser.add_argument('--data_root', type=str, default='/mnt/Fetal16_1', help='Dataset root: class_name/foldX/*.jpg')
parser.add_argument('--clip_weights', type=str, default='/mnt/CLIP-main/clip/ViT-B-32.pt', help='CLIP model name or path')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--weight_decay', type=float, default=1e-4)
parser.add_argument('--mixup_alpha', type=float, default=0.0, help='0 disables mixup (default). >0 enables mixup.')
parser.add_argument('--freeze_text', action='store_true', help='Freeze text encoder (if set, text features are fixed)')
parser.add_argument('--save_dir', type=str, default='./results_yuan_xing_44', help='directory to save figures/logs/models')
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(args.seed)

device = args.device
os.makedirs(args.save_dir, exist_ok=True)
FIG_DIR = os.path.join(args.save_dir, 'figures')
MODELS_DIR = os.path.join(args.save_dir, 'models')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# -----------------------
# Utilities
# -----------------------
def mixup_data(x, y, alpha):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(x.size(0)).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

class FetalBrainDataset(Dataset):
    def __init__(self, samples, class_to_idx, transform):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        path, cls = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), self.class_to_idx[cls]

def make_samples_by_index(data_root, idx):
    classes = sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cls_to_folds = {c: sorted(os.listdir(os.path.join(data_root, c))) for c in classes}
    train, val = [], []
    for c in classes:
        folds = cls_to_folds[c]
        assert len(folds) > 0, f"{c} 下未发现 fold 子目录"
        vf = folds[idx % len(folds)]
        for f in folds:
            folder = os.path.join(data_root, c, f)
            if not os.path.isdir(folder):
                continue
            for img in os.listdir(folder):
                if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')):
                    rec = (os.path.join(folder, img), c)
                    if f == vf:
                        val.append(rec)
                    else:
                        train.append(rec)
    return train, val, class_to_idx, cls_to_folds, classes

@torch.no_grad()
def evaluate(model, loader, text_tokens, device):
    """Evaluate using image-text similarity."""
    model.eval()
    ce_eval = nn.CrossEntropyLoss(reduction='sum')
    preds, labs, probs = [], [], []
    loss_sum, total = 0.0, 0
    feats_all = []  # optional, not used for metrics
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        # image features
        img_feat = model.encode_image(imgs).float()
        img_feat = img_feat / img_feat.norm(dim=1, keepdim=True)
        # text features (compute on-the-fly; if frozen, could be cached)
        text_feat = model.encode_text(text_tokens).float()
        text_feat = text_feat / text_feat.norm(dim=1, keepdim=True)
        # similarity logits with temperature
        logits = img_feat @ text_feat.T * model.logit_scale.exp()
        prob = F.softmax(logits, dim=1)
        loss_sum += ce_eval(logits, labels).item()
        total += labels.size(0)
        preds.extend(logits.argmax(1).cpu().tolist())
        labs.extend(labels.cpu().tolist())
        probs.append(prob.cpu())
        feats_all.append(img_feat.cpu())
    if total == 0:
        return None
    probs = torch.cat(probs, 0).numpy()
    feats_all = torch.cat(feats_all, 0).numpy()
    acc = accuracy_score(labs, preds)
    prec = precision_score(labs, preds, average='macro', zero_division=0)
    rec = recall_score(labs, preds, average='macro', zero_division=0)
    f1 = f1_score(labs, preds, average='macro', zero_division=0)
    try:
        auc_m = roc_auc_score(np.eye(probs.shape[1])[labs], probs, average='macro', multi_class='ovr')
    except Exception:
        auc_m = float('nan')
    val_loss = loss_sum / max(1, total)
    return dict(acc=acc, precision=prec, recall=rec, f1=f1, auc=auc_m, loss=val_loss), np.array(labs), probs, feats_all

def save_fold_checkpoint(idx, model_sd, results, models_dir):
    """Save the best epoch model state_dict for a fold."""
    fold_dir = os.path.join(models_dir, f"fold_{idx}")
    os.makedirs(fold_dir, exist_ok=True)
    torch.save(model_sd, os.path.join(fold_dir, f"fold_{idx}_model.pth"))
    combined = {'model': model_sd, 'cv_metrics': results}
    torch.save(combined, os.path.join(fold_dir, f"fold_{idx}_combined.pth"))
    print(f"Saved fold {idx} best checkpoint in: {fold_dir}")

def average_state_dicts(sd_list):
    if len(sd_list) == 0:
        raise ValueError("No state_dicts to average")
    keys = list(sd_list[0].keys())
    avg_sd = {}
    for k in keys:
        tensors = [sd[k].cpu().float() for sd in sd_list]
        avg_sd[k] = torch.stack(tensors, dim=0).mean(dim=0)
    return avg_sd

# -----------------------
# Transforms (use official CLIP normalization)
# -----------------------
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    RandomErasing(p=0.0)
])
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

# -----------------------
# Main
# -----------------------
def main():
    print("Device:", device)
    # 1. Load base model (float) on CPU as template
    base_model, _ = clip.load(args.clip_weights, device='cpu')
    base_model = base_model.float()

    # 2. Get class names and create text prompts
    classes = sorted(d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d)))
    assert len(classes) > 0, "No class folders found in data_root"
    M = max(len(os.listdir(os.path.join(args.data_root, c))) for c in classes)
    print(f"Detected classes: {classes}, per-class folds max M={M}")

    # Prepare text tokens for all classes (fixed prompts)
    text_descriptions = [f"a fetal brain ultrasound of {c}" for c in classes]
    text_tokens = clip.tokenize(text_descriptions).to(device)  # will be moved per fold, but keep on CPU for now
    # Note: text_tokens are moved to device inside each fold

    # Optionally freeze text encoder
    if args.freeze_text:
        for param in base_model.transformer.parameters():
            param.requires_grad = False
        print("Text encoder frozen.")

    model_sds = []   # store best model state_dicts (on CPU)
    fold_results = []
    all_val_labels = []
    all_val_probs = []
    all_val_feats = []

    for idx in range(M):
        print(f"\n=== Fold {idx} ===")

        # Deep copy base model to GPU for this fold
        model = copy.deepcopy(base_model).to(device)

        # Build datasets and loaders
        train_s, val_s, class_to_idx, folds, _ = make_samples_by_index(args.data_root, idx)
        train_ld = DataLoader(FetalBrainDataset(train_s, class_to_idx, train_tf),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_ld = DataLoader(FetalBrainDataset(val_s, class_to_idx, val_tf),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        # Optimizer (train all parameters)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()

        # Move text tokens to device (same for all batches in this fold)
        fold_text_tokens = text_tokens.to(device)

        # Tracking best epoch
        best_metrics = None
        best_score = -float('inf')
        best_labs, best_probs, best_feats = None, None, None
        best_model_sd = None

        for ep in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            n = 0
            for imgs, labels in train_ld:
                imgs, labels = imgs.to(device), labels.to(device)
                imgs_m, y_a, y_b, lam = mixup_data(imgs, labels, args.mixup_alpha)

                # Image features
                img_feat = model.encode_image(imgs_m).float()
                img_feat = img_feat / img_feat.norm(dim=1, keepdim=True)

                # Text features (compute each batch because model is updating)
                text_feat = model.encode_text(fold_text_tokens).float()
                text_feat = text_feat / text_feat.norm(dim=1, keepdim=True)

                # Logits with temperature
                logits = img_feat @ text_feat.T * model.logit_scale.exp()

                if args.mixup_alpha > 0:
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                else:
                    loss = criterion(logits, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * imgs.size(0)
                n += imgs.size(0)

            train_loss = running_loss / max(1, n)
            res = evaluate(model, val_ld, fold_text_tokens, device)
            if res:
                metrics, labs, probs, feats_val = res
                auc_val = metrics['auc'] if not np.isnan(metrics['auc']) else 0.0
                current_score = metrics['acc'] + metrics['f1'] + auc_val

                print(f"Epoch {ep}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={metrics['loss']:.4f} "
                      f"| acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f} | score={current_score:.4f}")

                if current_score > best_score:
                    best_score = current_score
                    best_metrics = metrics
                    best_labs, best_probs, best_feats = labs, probs, feats_val
                    # Save model state_dict (on CPU)
                    best_model_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # End of fold
        if best_model_sd is not None:
            save_fold_checkpoint(idx, best_model_sd, best_metrics or {}, MODELS_DIR)
            model_sds.append(best_model_sd)
            fold_results.append(best_metrics or {})
            all_val_labels.append(best_labs)
            all_val_probs.append(best_probs)
            all_val_feats.append(best_feats)
        else:
            print(f"Warning: Fold {idx} has no valid best epoch, skipping.")

        # Cleanup
        del model, optimizer
        torch.cuda.empty_cache()

    # CV summary
    valid_results = [r for r in fold_results if r]
    if valid_results:
        keys = ['acc', 'precision', 'recall', 'f1', 'auc']
        print("\n=== CV Summary (best epoch per fold) ===")
        for k in keys:
            vals = [r.get(k, np.nan) for r in valid_results]
            print(f"{k}: mean={np.nanmean(vals):.4f} std={np.nanstd(vals):.4f}")

    # Aggregated predictions
    if all_val_labels:
        y_true = np.concatenate(all_val_labels, axis=0)
        y_prob = np.concatenate(all_val_probs, axis=0)
        y_pred = np.argmax(y_prob, axis=1)
        for name, arr in [("labels", y_true), ("probs", y_prob), ("pred", y_pred)]:
            np.save(os.path.join(args.save_dir, f"all_val_{name}.npy"), arr)
        print(f"Saved aggregated validation predictions to {args.save_dir}")

    # Weight Averaging across folds
    print("\n[Averaging] Averaging best weights from all folds...")
    try:
        avg_sd = average_state_dicts(model_sds)

        # Create model with averaged weights
        avg_model = copy.deepcopy(base_model)
        avg_model.load_state_dict(avg_sd)

        torch.save({'model': avg_model.state_dict(), 'cv_summary': fold_results},
                   os.path.join(MODELS_DIR, "averaged_checkpoint.pth"))
        torch.save(avg_sd, os.path.join(MODELS_DIR, "averaged_model.pth"))
        print(f"Saved averaged checkpoint to: {MODELS_DIR}")
    except Exception as e:
        print(f"Averaging failed: {e}")

    print("Process finished.")

if __name__ == "__main__":
    main()