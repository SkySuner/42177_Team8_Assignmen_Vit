# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score
import timm

# =========================
# Dataset（复用你原来的）
# =========================
class SpinalDataset(torch.utils.data.Dataset):
    def __init__(self, img_root, label_file, subsets, transform=None):
        self.img_root = img_root
        self.subsets = subsets
        self.transform = transform
        self.df = pd.read_csv(label_file, header=None)
        self.df.columns = ["filename", "angle1", "angle2", "angle3"]

        self.file_map = {}
        for sub in subsets:
            folder = os.path.join(img_root, sub)
            for fname in os.listdir(folder):
                self.file_map[fname] = os.path.join(folder, fname)
        self.df = self.df[self.df["filename"].isin(self.file_map.keys())].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.file_map[row["filename"]]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor([row["angle1"], row["angle2"], row["angle3"]], dtype=torch.float32)
        return img, label


# =========================
# ViT 回归模型（保持一致）
# =========================
class ViTRegressor(nn.Module):
    def __init__(self, backbone="vit_base_patch16_224", pretrained=False, num_outputs=3):
        super(ViTRegressor, self).__init__()
        self.vit = timm.create_model(backbone, pretrained=pretrained)
        in_features = self.vit.head.in_features
        self.vit.head = nn.Linear(in_features, num_outputs)

    def forward(self, x):
        return self.vit(x)


# =========================
# 分类规则函数
# =========================
def cobb_to_class(angles):
    """angles: Tensor [B,3]"""
    max_angle = torch.max(angles, dim=1)[0]
    classes = torch.zeros_like(max_angle, dtype=torch.long)
    classes[(max_angle >= 10) & (max_angle < 25)] = 1
    classes[(max_angle >= 25) & (max_angle < 45)] = 2
    classes[(max_angle >= 45)] = 3
    return classes


# =========================
# 主测试逻辑
# =========================
if __name__ == "__main__":
    data_root = "Spinal-AI2024"
    test_label_file = os.path.join(data_root, "Cobb_spinal-AI2024-test_gt.txt")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = SpinalDataset(
        img_root=data_root,
        label_file=test_label_file,
        subsets=["Spinal-AI2024-subset5"],
        transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViTRegressor(backbone="vit_base_patch16_224", pretrained=False).to(device)
    model.load_state_dict(torch.load("checkpoints/vit_regressor.pth", map_location=device))
    model.eval()

    preds, trues = [], []

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Evaluating"):
            imgs = imgs.to(device)
            outputs = model(imgs)  # [B,3]
            pred_classes = cobb_to_class(outputs.cpu())
            true_classes = cobb_to_class(labels)  # labels是真实角度

            preds.extend(pred_classes.numpy())
            trues.extend(true_classes.numpy())

    acc = accuracy_score(trues, preds)
    print(f"✅ 分类准确率 (Normal/Mild/Moderate/Severe): {acc * 100:.2f}%")

    # 统计各类别数量
    import numpy as np
    from collections import Counter
    pred_counts = Counter(preds)
    true_counts = Counter(trues)
    print("预测类别分布:", pred_counts)
    print("真实类别分布:", true_counts)
