import os
import argparse
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import clip
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, confusion_matrix, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision.transforms import RandomErasing

# --- 参数设置 ---
parser = argparse.ArgumentParser(description='CLIP Zero-shot Testing on New Ultrasound Datasets')
parser.add_argument('--test_data_root', type=str, default='/mnt/data_4_2_0', help='Path to new test dataset')
parser.add_argument('--model_path', type=str, default='./resultslw_16_xing_k/models/averaged_checkpoint.pth', help='Path to your trained averaged model')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--save_dir', type=str, default='./test_results_0', help='Directory to save test results')
# parser.add_argument('--prompt', type=str, default='a fetal brain ultrasound of {}', help='Text prompt for zero-shot')
# parser.add_argument('--prompt', type=str, default='a fetal ultrasound image with {} findings', help='Text prompt for zero-shot')
parser.add_argument('--prompt', type=str, default='a fetal ultrasound of {}', help='Text prompt for zero-shot')

args = parser.parse_args()
device = args.device
os.makedirs(args.save_dir, exist_ok=True)

# --- 数据加载 ---
class SimpleFetalDataset(Dataset):
    def __init__(self, root, transform):
        self.samples = []
        # --- 核心修正：添加 self.transform 赋值 ---
        self.transform = transform 
        
        self.classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        for c in self.classes:
            class_dir = os.path.join(root, c)
            for root_now, _, files in os.walk(class_dir):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                        self.samples.append((os.path.join(root_now, f), self.class_to_idx[c]))
    
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        # 此时 self.transform 已正确定义
        return self.transform(img), label

# --- 绘图函数 ---
def plot_confusion_matrix(y_true, y_pred, classes, name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix: {name}')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(args.save_dir, f'{name}_cm.png'), dpi=300)
    plt.close()

# --- 自定义 AUC 计算（处理异常情况）---
def compute_multiclass_auc(y_true, y_score, average='macro'):
    """
    手动计算多分类 AUC，处理某些类别预测概率无变化的情况。
    对于无法计算 AUC 的类别，赋予 0.5（随机水平）。
    """
    n_classes = y_score.shape[1]
    auc_scores = []
    for i in range(n_classes):
        # 将当前类别作为正类，其余作为负类
        y_true_bin = (y_true == i).astype(int)
        y_score_bin = y_score[:, i]
        # 检查正类或负类是否只有一个值
        if len(np.unique(y_true_bin)) < 2:
            # 只有一个类别，无法计算 AUC，设为 0.5
            auc_scores.append(0.5)
            continue
        try:
            auc_i = roc_auc_score(y_true_bin, y_score_bin)
        except Exception as e:
            print(f"Warning: AUC for class {i} could not be computed ({e}), using 0.5")
            auc_i = 0.5
        auc_scores.append(auc_i)
    if average == 'macro':
        return np.mean(auc_scores)
    else:
        return auc_scores  # 返回列表，可根据需要扩展

def main():
    # 1. 加载 CLIP 模型
    print(f"Loading CLIP model and fine-tuned weights from {args.model_path}...")
    model, _ = clip.load("ViT-B-32.pt", device=device) # 注意：需与训练时架构一致
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # 加载微调后的全模型权重（包含视觉和文本编码器，如果你训练时动了的话）
    if 'clip_model' in checkpoint:
        model.load_state_dict(checkpoint['clip_model'])
    else:
        # 如果只存了 visual，则只加载 visual
        model.visual.load_state_dict(checkpoint)
    
    model.eval()

    # 2. 准备数据
    # clip_mean = (0.48145466, 0.4578275, 0.40821073)
    # clip_std = (0.26862954, 0.26130258, 0.27577711)
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        RandomErasing(p=0.0)
    ])


    dataset = SimpleFetalDataset(args.test_data_root, test_tf)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    class_names = dataset.classes
    print(f"Test Classes: {class_names}")

    # 3. 预计算文本特征 (Zero-shot Classifier)
    # 将类别名格式化为 Prompt
    texts = [args.prompt.format(c.replace('_', ' ')) for c in class_names]
    tokenized_texts = clip.tokenize(texts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(tokenized_texts)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # 4. 推理循环
    all_preds = []
    all_labels = []
    all_probs = []

    print("Starting Zero-shot Inference...")
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            
            # 提取图像特征
            image_features = model.encode_image(imgs)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            
            # 计算相似度 (Cosine Similarity)
            # logit_scale 是 CLIP 的一个可学习参数，用于缩放 softmax
            logit_scale = model.logit_scale.exp()
            logits = logit_scale * image_features @ text_features.t()
            
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    # 5. 指标计算
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # AUC 计算（增强鲁棒性）
    try:
        if len(class_names) == 2:
            auc_score = roc_auc_score(all_labels, all_probs[:, 1])
        else:
            auc_score = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except Exception as e:
        print(f"Standard AUC computation failed: {e}")
        print("Falling back to manual per-class AUC (setting uncomputable classes to 0.5)")
        auc_score = compute_multiclass_auc(all_labels, all_probs, average='macro')

    print(f"\n--- Results for {os.path.basename(args.test_data_root)} ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc_score:.4f}")

    # 6. 可视化
    plot_confusion_matrix(all_labels, all_preds, class_names, os.path.basename(args.test_data_root))

    # 保存结果到文件
    with open(os.path.join(args.save_dir, f"report_{os.path.basename(args.test_data_root)}.txt"), "w") as f:
        f.write(f"Dataset: {args.test_data_root}\n")
        f.write(f"Acc: {acc:.4f}\nPrec: {prec:.4f}\nRec: {rec:.4f}\nF1: {f1:.4f}\nAUC: {auc_score:.4f}\n")

if __name__ == '__main__':
    main()