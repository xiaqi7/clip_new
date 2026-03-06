#!/usr/bin/env python3
"""
clip_visual_kfold_like_magic_simple.py

- Uses CLIP visual encoder as feature extractor and trains a small classification head
- K-fold implemented using per-class fold subdirectories (make_samples_by_index)
- Two-stage hierarchical fine-tuning ADDED:
    Stage1: freeze visual encoder, train only head
    Stage2: unfreeze visual encoder, joint train visual + head
- FIXED: Reset model weights at the start of each fold to prevent data leakage.
- MODIFIED: Save weights of the best epoch per fold; average best weights across folds.
- ADDED: command-line flags --epochs1 and --epochs2 to explicitly control stage lengths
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
parser = argparse.ArgumentParser(description="Minimal CLIP visual K-fold (per-class folds) - two-stage fine-tune")
parser.add_argument('--data_root', type=str, default='/mnt/Fetal16_1', help='Dataset root: class_name/foldX/*.jpg')
parser.add_argument('--clip_weights', type=str, default='/mnt/CLIP-main/clip/ViT-B-32.pt', help='CLIP model name or path')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--epochs', type=int, default=30)
# New explicit stage args:
parser.add_argument('--epochs1', type=int, default=10, help='Number of epochs for Stage 1 (freeze visual). If not set, defaults to max(1, epochs//5).')
parser.add_argument('--epochs2', type=int, default=30, help='Number of epochs for Stage 2 (unfreeze visual). If not set, defaults to epochs - epochs1.')
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--weight_decay', type=float, default=1e-4)
parser.add_argument('--mixup_alpha', type=float, default=0.0, help='0 disables mixup (default). >0 enables mixup.')
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--save_dir', type=str, default='./results_yuan_xr_k2_16', help='directory to save figures/logs/models')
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

class HierarchicalHead(nn.Module):
    def __init__(self, dim, hidden, num_classes, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        return self.fc2(x)

@torch.no_grad()
def evaluate(model, head, loader):
    model.eval()
    head.eval()
    ce_eval = nn.CrossEntropyLoss(reduction='sum')
    preds, labs, probs = [], [], []
    loss_sum, total = 0.0, 0
    feats_all = []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        feats = model.encode_image(imgs).float()
        feats = feats / feats.norm(dim=1, keepdim=True)
        logits = head(feats)
        prob = F.softmax(logits, dim=1)
        loss_sum += ce_eval(logits, labels).item()
        total += labels.size(0)
        preds.extend(logits.argmax(1).cpu().tolist())
        labs.extend(labels.cpu().tolist())
        probs.append(prob.cpu())
        feats_all.append(feats.cpu())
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

def save_fold_checkpoint(idx, visual_sd, head_sd, results, models_dir):
    """Save the best epoch weights for a fold."""
    fold_dir = os.path.join(models_dir, f"fold_{idx}")
    os.makedirs(fold_dir, exist_ok=True)
    torch.save(visual_sd, os.path.join(fold_dir, f"fold_{idx}_visual.pth"))
    torch.save(head_sd, os.path.join(fold_dir, f"fold_{idx}_head.pth"))
    combined = {'visual': visual_sd, 'head': head_sd, 'cv_metrics': results}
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
# Transforms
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

# 官方 CLIP 的标准化参数
# clip_mean = (0.48145466, 0.4578275, 0.40821073)
# clip_std = (0.26862954, 0.26130258, 0.27577711)

# train_tf = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
#     transforms.RandomHorizontalFlip(),
#     transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
#     transforms.ToTensor(),
#     transforms.Normalize(clip_mean, clip_std),  # 使用官方参数
#     RandomErasing(p=0.3)
# ])

# val_tf = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.CenterCrop(224),
#     transforms.ToTensor(),
#     transforms.Normalize(clip_mean, clip_std)   # 使用官方参数
# ])

# -----------------------
# Main
# -----------------------
def main():
    print("Device:", device)
    # 1. 初始加载“母版”模型并转为 float，保持在 CPU 或直接作为模板
    base_model, _ = clip.load(args.clip_weights, device='cpu')
    base_model = base_model.float()

    classes = sorted(d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d)))
    assert len(classes) > 0, "No class folders found in data_root"
    M = max(len(os.listdir(os.path.join(args.data_root, c))) for c in classes)
    print(f"Detected classes: {classes}, per-class folds max M={M}")

    # 获取特征维度 (只需一次)
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224)
        feat_dim = base_model.encode_image(dummy).shape[1]

    visual_sds = []   # will store best visual state_dicts (on CPU)
    head_sds = []     # will store best head state_dicts (on CPU)
    fold_results = []
    all_val_labels = []
    all_val_probs = []
    all_val_feats = []

    for idx in range(M):
        print(f"\n=== Fold {idx} ===")

        # 从母版深拷贝一个干净的模型到 GPU
        model = copy.deepcopy(base_model).to(device)
        head = HierarchicalHead(feat_dim, 256, len(classes), args.dropout).to(device)

        train_s, val_s, class_to_idx, folds, _ = make_samples_by_index(args.data_root, idx)
        train_ld = DataLoader(FetalBrainDataset(train_s, class_to_idx, train_tf),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_ld = DataLoader(FetalBrainDataset(val_s, class_to_idx, val_tf),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        # --- Hierarchical Two-stage Fine-tuning ADDED ---
        # Determine stage lengths using CLI flags if provided; otherwise fall back to default split.
        if args.epochs1 is not None and args.epochs2 is not None:
            stage1_epochs = max(0, int(args.epochs1))
            stage2_epochs = max(0, int(args.epochs2))
            print(f"Using explicit --epochs1={stage1_epochs}, --epochs2={stage2_epochs} (sum may differ from --epochs).")
        elif args.epochs1 is not None:
            stage1_epochs = max(0, int(args.epochs1))
            stage2_epochs = max(0, args.epochs - stage1_epochs)
            print(f"Using explicit --epochs1={stage1_epochs}; stage2 computed as {stage2_epochs} (from --epochs).")
        elif args.epochs2 is not None:
            stage2_epochs = max(0, int(args.epochs2))
            stage1_epochs = max(0, args.epochs - stage2_epochs)
            # ensure at least 0 for stage1; keep previous default behavior of >=1 only when none provided
            print(f"Using explicit --epochs2={stage2_epochs}; stage1 computed as {stage1_epochs} (from --epochs).")
        else:
            stage1_epochs = max(1, args.epochs // 5)
            stage2_epochs = args.epochs - stage1_epochs
            print(f"Two-stage schedule (default): Stage1 (freeze visual) epochs={stage1_epochs}, Stage2 (unfreeze) epochs={stage2_epochs}")

        # Stage1: freeze visual encoder; train head only
        for p in model.visual.parameters():
            p.requires_grad = False
        # explicitly enable head params
        for p in head.parameters():
            p.requires_grad = True

        # create optimizer for head only
        params_stage1 = list(head.parameters())
        optimizer = torch.optim.AdamW(params_stage1, lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()

        # record best across both stages
        best_metrics = None
        best_score = -float('inf')
        best_labs, best_probs, best_feats = None, None, None
        best_visual_sd = None
        best_head_sd = None

        # run Stage1 (may be 0)
        for ep in range(1, stage1_epochs + 1):
            model.train()
            head.train()
            running_loss = 0.0
            n = 0
            for imgs, labels in train_ld:
                imgs, labels = imgs.to(device), labels.to(device)
                imgs_m, y_a, y_b, lam = mixup_data(imgs, labels, args.mixup_alpha)

                feats = model.encode_image(imgs_m).float()
                feats = feats / feats.norm(dim=1, keepdim=True)
                logits = head(feats)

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
            res = evaluate(model, head, val_ld)
            if res:
                metrics, labs, probs, feats_val = res
                auc_val = metrics['auc'] if not np.isnan(metrics['auc']) else 0.0
                current_score = metrics['acc'] + metrics['f1'] + auc_val  # 综合得分
                print(f"[Stage1] Epoch {ep}/{stage1_epochs} | train_loss={train_loss:.4f} | val_loss={metrics['loss']:.4f} "
                      f"| acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f} | score={current_score:.4f}")

                if current_score > best_score:
                    best_score = current_score
                    best_metrics = metrics
                    best_labs, best_probs, best_feats = labs, probs, feats_val
                    best_visual_sd = {k: v.cpu().clone() for k, v in model.visual.state_dict().items()}
                    best_head_sd = {k: v.cpu().clone() for k, v in head.state_dict().items()}

        # Stage2: unfreeze visual encoder; joint train visual + head (may be 0)
        for p in model.visual.parameters():
            p.requires_grad = True
        # recreate optimizer for joint parameters
        params_stage2 = list(model.visual.parameters()) + list(head.parameters())
        optimizer = torch.optim.AdamW(params_stage2, lr=args.lr, weight_decay=args.weight_decay)

        for ep in range(1, stage2_epochs + 1):
            model.train()
            head.train()
            running_loss = 0.0
            n = 0
            for imgs, labels in train_ld:
                imgs, labels = imgs.to(device), labels.to(device)
                imgs_m, y_a, y_b, lam = mixup_data(imgs, labels, args.mixup_alpha)

                feats = model.encode_image(imgs_m).float()
                feats = feats / feats.norm(dim=1, keepdim=True)
                logits = head(feats)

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
            res = evaluate(model, head, val_ld)
            if res:
                metrics, labs, probs, feats_val = res
                auc_val = metrics['auc'] if not np.isnan(metrics['auc']) else 0.0
                current_score = metrics['acc'] + metrics['f1'] + auc_val  # 综合得分
                print(f"[Stage2] Epoch {ep}/{stage2_epochs} | train_loss={train_loss:.4f} | val_loss={metrics['loss']:.4f} "
                      f"| acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} auc={metrics['auc']:.4f} | score={current_score:.4f}")

                if current_score > best_score:
                    best_score = current_score
                    best_metrics = metrics
                    best_labs, best_probs, best_feats = labs, probs, feats_val
                    best_visual_sd = {k: v.cpu().clone() for k, v in model.visual.state_dict().items()}
                    best_head_sd = {k: v.cpu().clone() for k, v in head.state_dict().items()}

        # 折结束后，保存最佳 epoch 的权重和指标
        if best_visual_sd is not None and best_head_sd is not None:
            save_fold_checkpoint(idx, best_visual_sd, best_head_sd, best_metrics or {}, MODELS_DIR)
            visual_sds.append(best_visual_sd)
            head_sds.append(best_head_sd)
            fold_results.append(best_metrics or {})
            all_val_labels.append(best_labs)
            all_val_probs.append(best_probs)
            all_val_feats.append(best_feats)
        else:
            # 如果没有有效验证（理论上不会发生），则跳过
            print(f"Warning: Fold {idx} has no valid best epoch, skipping.")

        # 清理显存
        del model, head, optimizer
        torch.cuda.empty_cache()

    # CV summary (基于每折最佳指标)
    valid_results = [r for r in fold_results if r]
    if valid_results:
        keys = ['acc', 'precision', 'recall', 'f1', 'auc']
        print("\n=== CV Summary (best epoch per fold) ===")
        for k in keys:
            vals = [r.get(k, np.nan) for r in valid_results]
            print(f"{k}: mean={np.nanmean(vals):.4f} std={np.nanstd(vals):.4f}")

    # Aggregated predictions (来自每折最佳 epoch)
    if all_val_labels:
        y_true = np.concatenate(all_val_labels, axis=0)
        y_prob = np.concatenate(all_val_probs, axis=0)
        y_pred = np.argmax(y_prob, axis=1)
        for name, arr in [("labels", y_true), ("probs", y_prob), ("pred", y_pred)]:
            np.save(os.path.join(args.save_dir, f"all_val_{name}.npy"), arr)
        print(f"Saved aggregated validation predictions to {args.save_dir}")

    # Weight Averaging (使用每折最佳权重)
    print("\n[Averaging] Averaging best weights from all folds...")
    try:
        avg_visual_sd = average_state_dicts(visual_sds)
        avg_head_sd = average_state_dicts(head_sds)

        # 使用模板重新组装平均后的模型
        avg_model = copy.deepcopy(base_model)
        avg_model.visual.load_state_dict(avg_visual_sd)

        torch.save({'clip_model': avg_model.state_dict(), 'head': avg_head_sd, 'cv_summary': fold_results},
                   os.path.join(MODELS_DIR, "averaged_checkpoint.pth"))
        torch.save(avg_visual_sd, os.path.join(MODELS_DIR, "averaged_visual.pth"))
        torch.save(avg_head_sd, os.path.join(MODELS_DIR, "averaged_head.pth"))
        print(f"Saved averaged checkpoint to: {MODELS_DIR}")
    except Exception as e:
        print(f"Averaging failed: {e}")

    print("Process finished.")

if __name__ == "__main__":
    main()