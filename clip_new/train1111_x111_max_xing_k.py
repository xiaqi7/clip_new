# File: clip_learnable_alpha_saveavg.py
import os
import argparse
import numpy as np
from PIL import Image
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import RandomErasing
import clip  # ensure openai/CLIP installed
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, precision_recall_fscore_support
)
from sklearn.manifold import TSNE  # t-SNE
import matplotlib
import matplotlib.pyplot as plt
import warnings

# --- 参数与设置 ---
parser = argparse.ArgumentParser(description='CLIP Fine-tune with Learnable Alpha + CVPR Plots + t-SNE/UMAP (save per-fold + avg)')
parser.add_argument('--data_root', type=str, default='/mnt/Fetal16_1', help='Dataset root')
parser.add_argument('--weights', type=str, default='/mnt/CLIP-main/clip/ViT-B-32.pt', help='CLIP weights')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--epochs1', type=int, default=10)
parser.add_argument('--epochs2', type=int, default=30)
parser.add_argument('--lr_head', type=float, default=2e-4)
parser.add_argument('--lr_full', type=float, default=2e-5)
parser.add_argument('--weight_decay', type=float, default=1e-4)
parser.add_argument('--max_grad_norm', type=float, default=1.0)
parser.add_argument('--fusion_alpha_init', type=float, default=0.5)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--mixup_alpha', type=float, default=0.4)
parser.add_argument('--label_smooth', type=float, default=0.1)
parser.add_argument('--save_dir', type=str, default='./resultslw_16_xing_k', help='directory to save figures/logs/models')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--embed_max_points', type=int, default=8000)
parser.add_argument('--tsne_perplexity', type=float, default=30.0)
parser.add_argument('--tsne_learning_rate', type=float, default=200.0)
parser.add_argument('--umap_n_neighbors', type=int, default=15)
parser.add_argument('--umap_min_dist', type=float, default=0.1)

args = parser.parse_args()
device = args.device

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(args.seed)

def set_cvpr_style():
    matplotlib.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'lines.linewidth': 2.0,
        'axes.grid': True,
        'grid.alpha': 0.2,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.dpi': 300
    })
set_cvpr_style()

FIG_DIR = os.path.join(args.save_dir, 'figures')
MODELS_DIR = os.path.join(args.save_dir, 'models')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# --- 工具函数 ---
def mixup_data(x, y, alpha):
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
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, cls = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), self.class_to_idx[cls]

def make_samples_by_index(data_root, idx):
    classes = sorted(d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)))
    class_to_idx = {c:i for i,c in enumerate(classes)}
    cls_to_folds = {c: sorted(os.listdir(os.path.join(data_root,c))) for c in classes}
    train, val = [], []
    for c in classes:
        folds = cls_to_folds[c]
        assert len(folds) > 0, f"{c} 类下未发现fold子目录"
        vf = folds[idx % len(folds)]
        for f in folds:
            folder = os.path.join(data_root, c, f)
            for img in os.listdir(folder):
                if img.lower().endswith(('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp')):
                    rec = (os.path.join(folder, img), c)
                    if f == vf: val.append(rec)
                    else: train.append(rec)
    return train, val, class_to_idx, cls_to_folds, classes

class HierarchicalHead(nn.Module):
    def __init__(self, dim, hidden, num_classes, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x):
        x = self.fc1(x); x = self.act(x)
        x = self.drop(x); return self.fc2(x)

@torch.no_grad()
def evaluate(model, text_feats, head, loader, alpha, return_details=False):
    model.eval(); head.eval()
    ce_eval = nn.CrossEntropyLoss(reduction='sum')
    preds, labs, probs = [], [], []
    feats_all = []
    loss_sum, total = 0.0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        feats = model.encode_image(imgs).float()
        feats = feats / feats.norm(dim=1, keepdim=True)
        logits_h = head(feats)
        logits_c = model.logit_scale.exp() * feats @ text_feats.t()
        a = torch.clamp(alpha, 0, 1)
        logits = a * logits_h + (1-a) * logits_c
        prob = F.softmax(logits, dim=1)
        loss_sum += ce_eval(logits, labels).item()
        total += labels.size(0)
        preds.extend(logits.argmax(1).cpu().tolist())
        labs.extend(labels.cpu().tolist())
        probs.append(prob.cpu())
        feats_all.append(feats.cpu())
    probs = torch.cat(probs, 0).numpy()
    feats_all = torch.cat(feats_all, 0).numpy()
    acc   = accuracy_score(labs, preds)
    prec  = precision_score(labs, preds, average='macro', zero_division=0)
    rec   = recall_score(labs, preds, average='macro', zero_division=0)
    f1    = f1_score(labs, preds, average='macro', zero_division=0)
    try:
        auc_m = roc_auc_score(np.eye(probs.shape[1])[labs], probs, average='macro', multi_class='ovr')
    except Exception:
        auc_m = 0.0
    val_loss = loss_sum / max(1,total)
    if return_details:
        return acc, auc_m, prec, rec, f1, val_loss, np.array(labs), probs, feats_all
    else:
        return acc, auc_m, prec, rec, f1

history = {
    "train_loss": [], "val_loss": [], "val_acc": [],
    "val_auc": [], "val_precision": [], "val_recall": [], "val_f1": []
}

def train_phase(model, text_feats, head, alpha, train_loader, val_loader, params, lr, epochs, phase_name):
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * max(1,len(train_loader)),
        pct_start=0.3, anneal_strategy='cos'
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smooth)
    best_score, best_metrics = -1, {}
    last_labels, last_probs, last_feats = None, None, None
    for ep in range(epochs):
        model.train(); head.train()
        running_loss, total = 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            imgs_m, y_a, y_b, lam = mixup_data(imgs, labels, args.mixup_alpha)
            feats = model.encode_image(imgs_m).float()
            feats = feats / feats.norm(dim=1, keepdim=True)
            logits_h = head(feats)
            logits_c = model.logit_scale.exp() * feats @ text_feats.t()
            a = torch.clamp(alpha, 0, 1)
            logits = a * logits_h + (1-a) * logits_c
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step(); scheduler.step()
            running_loss += loss.item() * imgs.size(0)
            total += imgs.size(0)
        avg_train_loss = running_loss / max(1,total)
        acc, auc_m, prec, rec, f1, val_loss, labs, probs, feats_val = evaluate(
            model, text_feats, head, val_loader, alpha, return_details=True
        )
        last_labels, last_probs, last_feats = labs, probs, feats_val
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(acc)
        history["val_auc"].append(auc_m)
        history["val_precision"].append(prec)
        history["val_recall"].append(rec)
        history["val_f1"].append(f1)
        print(f"{phase_name} Epoch {ep+1}/{epochs} | "
              f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
              f"acc={acc:.4f} auc={auc_m:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")
        score = acc + auc_m + f1
        if score > best_score:
            best_score = score
            best_metrics = dict(acc=acc, auc=auc_m, precision=prec, recall=rec, f1=f1)
    return best_metrics, last_labels, last_probs, last_feats

# --- 绘图函数 ---
def _savefig(path):
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()

def _get_cmap(n_classes):
    if n_classes <= 10: return matplotlib.colormaps['tab10'].resampled(n_classes)
    elif n_classes <= 20: return matplotlib.colormaps['tab20'].resampled(n_classes)
    else: return matplotlib.colormaps['gist_ncar'].resampled(n_classes)

def plot_series(y, title, ylabel, filename):
    plt.figure(figsize=(6.5,4.5))
    plt.plot(np.arange(1, len(y)+1), y, marker='o')
    plt.title(title); plt.xlabel('Epoch (global)'); plt.ylabel(ylabel)
    _savefig(os.path.join(FIG_DIR, filename))

def plot_confusion_matrices(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    tick_marks = np.arange(len(class_names))
    for norm in [False, True]:
        plt.figure(figsize=(10,8))
        data = cm.astype('float') / cm.sum(axis=1, keepdims=True).clip(min=1) if norm else cm
        im = plt.imshow(data, interpolation='nearest', cmap='Blues')
        plt.title('Normalized Confusion Matrix' if norm else 'Confusion Matrix')
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.xticks(tick_marks, class_names, rotation=0); plt.yticks(tick_marks, class_names)
        thresh = data.max() / 2.
        for i, j in np.ndindex(data.shape):
            plt.text(j, i, f"{data[i,j]:.2f}" if norm else format(int(data[i,j]), 'd'),
                     ha="center", va="center", color="white" if data[i,j] > thresh else "black")
        plt.ylabel('True'); plt.xlabel('Predicted')
        _savefig(os.path.join(FIG_DIR, f'confusion_matrix{"_norm" if norm else ""}.png'))

def plot_roc_curves(y_true, y_prob, class_names):
    n_classes = len(class_names)
    y_true_bin = np.eye(n_classes)[y_true]
    plt.figure(figsize=(7,6))
    aucs, cmap = [], _get_cmap(n_classes)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr); aucs.append(roc_auc)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.2f})", color=cmap(i))
    plt.plot([0,1],[0,1],'k--',linewidth=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves (AUC_macro={np.mean(aucs):.2f})")
    plt.legend(ncol=2, frameon=True)
    _savefig(os.path.join(FIG_DIR, "roc_curve.png"))

def plot_pr_curves(y_true, y_prob, class_names):
    n_classes = len(class_names)
    y_true_bin = np.eye(n_classes)[y_true]
    plt.figure(figsize=(7,6))
    aps, cmap = [], _get_cmap(n_classes)
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_prob[:, i]); aps.append(ap)
        plt.plot(recall, precision, label=f"{class_names[i]} (AP={ap:.2f})", color=cmap(i))
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curves (AP_macro={np.mean(aps):.2f})")
    plt.legend(ncol=2, frameon=True)
    _savefig(os.path.join(FIG_DIR, "pr_curve.png"))

def plot_per_class_bars(y_true, y_pred, class_names):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    x = np.arange(len(class_names)); w = 0.26
    plt.figure(figsize=(9,6))
    plt.bar(x - w, p, width=w, label='Precision')
    plt.bar(x, r, width=w, label='Recall')
    plt.bar(x + w, f, width=w, label='F1')
    plt.xticks(x, class_names); plt.ylabel('Score'); plt.ylim(0, 1.05); plt.legend()
    _savefig(os.path.join(FIG_DIR, "per_class_metrics.png"))

def plot_overall_bars(y_true, y_pred):
    metrics = [accuracy_score(y_true, y_pred),
               precision_score(y_true, y_pred, average='macro', zero_division=0),
               recall_score(y_true, y_pred, average='macro', zero_division=0),
               f1_score(y_true, y_pred, average='macro', zero_division=0)]
    plt.figure(figsize=(6.5,4.5))
    plt.bar(['Acc','Prec','Rec','F1'], metrics, width=0.55)
    for i, v in enumerate(metrics): plt.text(i, v+0.02, f"{v:.3f}", ha='center')
    plt.ylim(0, 1.05); plt.ylabel('Score'); plt.title('Overall Metrics')
    _savefig(os.path.join(FIG_DIR, "overall_metrics.png"))

def plot_prediction_pie(y_pred, class_names):
    counts = np.bincount(y_pred, minlength=len(class_names))
    plt.figure(figsize=(6.5,6.5))
    plt.pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90)
    plt.title('Prediction Distribution')
    _savefig(os.path.join(FIG_DIR, "prediction_pie.png"))

def _subsample_for_embed(feats, labels, max_points, seed=42):
    if feats.shape[0] <= max_points: return feats, labels
    rng = np.random.default_rng(seed)
    idx = rng.choice(feats.shape[0], size=max_points, replace=False)
    return feats[idx], labels[idx]

def plot_tsne(feats, labels, class_names, perplexity=30.0, lr=200.0, seed=42, filename='tsne_2d.png'):
    tsne = TSNE(n_components=2, perplexity=perplexity, learning_rate=lr, init='pca', random_state=seed)
    emb = tsne.fit_transform(feats)
    plt.figure(figsize=(7.2,6.2)); cmap = _get_cmap(len(class_names))
    for c in range(len(class_names)):
        sel = (labels == c)
        if sel.sum() > 0: plt.scatter(emb[sel, 0], emb[sel, 1], s=10, label=class_names[c], color=cmap(c))
    plt.title('t-SNE'); plt.legend(ncol=2); _savefig(os.path.join(FIG_DIR, filename))

def plot_umap(feats, labels, class_names, n_neighbors=15, min_dist=0.1, seed=42, filename='umap_2d.png'):
    try:
        import umap.umap_ as umap
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
        emb = reducer.fit_transform(feats)
        plt.figure(figsize=(7.2,6.2)); cmap = _get_cmap(len(class_names))
        for c in range(len(class_names)):
            sel = (labels == c)
            if sel.sum() > 0: plt.scatter(emb[sel, 0], emb[sel, 1], s=10, label=class_names[c], color=cmap(c))
        plt.title('UMAP'); plt.legend(ncol=2); _savefig(os.path.join(FIG_DIR, filename))
    except: pass

# --- 模型保存与平均 ---
def save_fold_checkpoint(idx, model, head, alpha, results, models_dir):
    fold_dir = os.path.join(models_dir, f"fold_{idx}")
    os.makedirs(fold_dir, exist_ok=True)
    torch.save(model.visual.state_dict(), os.path.join(fold_dir, f"fold_{idx}_visual.pth"))
    torch.save(head.state_dict(), os.path.join(fold_dir, f"fold_{idx}_head.pth"))
    torch.save({'alpha': float(alpha)}, os.path.join(fold_dir, f"fold_{idx}_alpha.pth"))
    torch.save({'clip_model': model.state_dict(), 'head': head.state_dict(), 'alpha': float(alpha), 'cv_metrics': results},
               os.path.join(fold_dir, f"fold_{idx}_combined.pth"))

def average_state_dicts(sd_list):
    keys = sd_list[0].keys()
    avg_sd = {}
    for k in keys:
        avg_sd[k] = torch.stack([sd[k].cpu().float() for sd in sd_list]).mean(0)
    return avg_sd

# --- 主函数 ---
def main():
    # 1) 加载原始模型作为“母版” (保持在 CPU)
    base_model, _ = clip.load(args.weights, device='cpu')
    base_model = base_model.float()

    classes = sorted(d for d in os.listdir(args.data_root) if os.path.isdir(os.path.join(args.data_root, d)))
    
    # 2) 预计算文本特征 (由于文本编码器在微调中不改变)
    tokens = clip.tokenize([f"a fetal brain ultrasound of {c.replace('_',' ')}" for c in classes])
    with torch.no_grad():
        # 这里临时用 GPU 算一下文本特征
        temp_model = copy.deepcopy(base_model).to(device)
        text_feats = temp_model.encode_text(tokens.to(device)).float()
        text_feats = text_feats / text_feats.norm(dim=1, keepdim=True)
        del temp_model


    train_tf = transforms.Compose([
        transforms.Resize((224,224)), 
        transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
        transforms.RandomHorizontalFlip(), 
        transforms.ColorJitter(0.2,0.2,0.2,0.1),
        transforms.ToTensor(), 
        transforms.Normalize((0.5,)*3,(0.5,)*3), 
        RandomErasing(p=0.3)
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224,224)), 
        transforms.CenterCrop(224),
        transforms.ToTensor(), 
        transforms.Normalize((0.5,)*3,(0.5,)*3)
    ])
    

    M = max(len(os.listdir(os.path.join(args.data_root, c))) for c in classes)
    visual_sds, head_sds, alpha_vals, results = [], [], [], []
    all_val_labels, all_val_probs, all_val_feats = [], [], []

    for idx in range(M):
        print(f"\n=== Fold {idx} ===")
        
        # 【关键修复】：每一折重新克隆原始权重到 GPU
        model = copy.deepcopy(base_model).to(device)
        
        train_s, val_s, class_to_idx, folds, _ = make_samples_by_index(args.data_root, idx)
        train_ld = DataLoader(FetalBrainDataset(train_s, class_to_idx, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_ld = DataLoader(FetalBrainDataset(val_s, class_to_idx, val_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        head = HierarchicalHead(512, 256, len(classes), args.dropout).to(device)
        alpha = nn.Parameter(torch.tensor(args.fusion_alpha_init).to(device))

        # Stage 1
        for p in model.visual.parameters(): p.requires_grad = False
        best1, _, _, _ = train_phase(model, text_feats, head, alpha, train_ld, val_ld, list(head.parameters())+[alpha], args.lr_head, args.epochs1, 'Stage1')
        
        # Stage 2
        for p in model.visual.parameters(): p.requires_grad = True
        best2, labs, probs, feats_v = train_phase(model, text_feats, head, alpha, train_ld, val_ld, list(model.visual.parameters())+list(head.parameters())+[alpha], args.lr_full, args.epochs2, 'Stage2')

        # 保存与收集
        save_fold_checkpoint(idx, model, head, alpha, best2, MODELS_DIR)
        visual_sds.append(copy.deepcopy(model.visual.state_dict()))
        head_sds.append(copy.deepcopy(head.state_dict()))
        alpha_vals.append(float(alpha.detach().cpu()))
        all_val_labels.append(labs); all_val_probs.append(probs); all_val_feats.append(feats_v)
        results.append(best2)

        # 【优化】：手动清理显存
        del model, head, alpha
        torch.cuda.empty_cache()

    # --- 总结与绘图 ---
    avg = {k: sum(r[k] for r in results)/len(results) for k in results[0]}
    print(f"\n=== CV Summary ===")
    print(f"Avg Acc: {avg['acc']:.4f}")
    print(f"Avg AUC: {avg['auc']:.4f}")
    print(f"Avg Precision: {avg['precision']:.4f}")
    print(f"Avg Recall: {avg['recall']:.4f}")
    print(f"Avg F1: {avg['f1']:.4f}")

    y_true, y_prob = np.concatenate(all_val_labels), np.concatenate(all_val_probs)
    y_pred, feats = np.argmax(y_prob, 1), np.concatenate(all_val_feats)

    plot_series(history["train_loss"], "Training Loss", "Loss", "train_loss.png")
    plot_series(history["val_acc"], "Val Acc", "Acc", "val_acc.png")
    plot_confusion_matrices(y_true, y_pred, classes)
    plot_roc_curves(y_true, y_prob, classes)
    plot_pr_curves(y_true, y_prob, classes)
    plot_per_class_bars(y_true, y_pred, classes)
    plot_overall_bars(y_true, y_pred)
    plot_prediction_pie(y_pred, classes)

    f_s, l_s = _subsample_for_embed(feats, y_true, args.embed_max_points, args.seed)
    plot_tsne(f_s, l_s, classes, filename='tsne_2d.png')
    plot_umap(f_s, l_s, classes, filename='umap_2d.png')

    # --- 权重平均 ---
    print("\n[Averaging] Saving averaged model...")
    avg_v_sd = average_state_dicts(visual_sds)
    avg_h_sd = average_state_dicts(head_sds)
    avg_a = float(np.mean(alpha_vals))
    
    final_model = copy.deepcopy(base_model)
    final_model.visual.load_state_dict(avg_v_sd)
    torch.save({'clip_model': final_model.state_dict(), 'head': avg_h_sd, 'alpha': avg_a, 'cv_summary': avg},
               os.path.join(MODELS_DIR, "averaged_checkpoint.pth"))
    print("Process finished.")

if __name__ == '__main__':
    main()