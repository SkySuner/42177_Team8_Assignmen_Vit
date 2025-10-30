# -*- coding: utf-8 -*-
import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
import timm  # ✅ 用于加载 ViT
# =========================
# 1️⃣ 自定义 Dataset（自动从多个文件夹查找图像）
# =========================
class SpinalDataset(Dataset):
    def __init__(self, img_root, label_file, subsets, transform=None):
        self.img_root = img_root
        self.subsets = subsets
        self.transform = transform

        # 读取标注文件
        self.df = pd.read_csv(label_file, header=None)
        self.df.columns = ["filename", "angle1", "angle2", "angle3"]

        # 建立 filename -> 文件路径 映射
        self.file_map = {}
        for sub in subsets:
            folder = os.path.join(img_root, sub)
            for fname in os.listdir(folder):
                self.file_map[fname] = os.path.join(folder, fname)

        # 保留存在于 file_map 中的样本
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
# 2️⃣ ViT 模型定义（回归3个角度）
# =========================
class ViTRegressor(nn.Module):
    def __init__(self, backbone="vit_base_patch16_224", pretrained=True, num_outputs=3):
        super(ViTRegressor, self).__init__()
        self.vit = timm.create_model(backbone, pretrained=pretrained)
        in_features = self.vit.head.in_features
        self.vit.head = nn.Linear(in_features, num_outputs)

    def forward(self, x):
        return self.vit(x)


# =========================
# 3️⃣ 主程序
# =========================
if __name__ == '__main__':
    data_root = "Spinal-AI2024"
    train_label_file = os.path.join(data_root, "Cobb_spinal-AI2024-train_gt.txt")
    test_label_file  = os.path.join(data_root, "Cobb_spinal-AI2024-test_gt.txt")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = SpinalDataset(
        img_root=data_root,
        label_file=train_label_file,
        subsets=["Spinal-AI2024-subset1", "Spinal-AI2024-subset2", "Spinal-AI2024-subset3", "Spinal-AI2024-subset4"],
        transform=transform
    )

    test_dataset = SpinalDataset(
        img_root=data_root,
        label_file=test_label_file,
        subsets=["Spinal-AI2024-subset5"],
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    print(f"✅ 训练样本数: {len(train_dataset)}")
    print(f"✅ 测试样本数: {len(test_dataset)}")

    # =========================
    # 4️⃣ 模型、优化器、损失函数
    # =========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViTRegressor(backbone="vit_base_patch16_224", pretrained=True).to(device)

    criterion = nn.MSELoss()  # 可以换成 MSELoss()，MAE 对异常更鲁棒
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)

    epochs = 30
    train_losses, test_maes = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{epochs}]")

        for imgs, labels in train_bar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"📦 Epoch [{epoch+1}/{epochs}] 平均训练损失: {avg_loss:.4f}")

        # 测试 MAE
        model.eval()
        mae = 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                mae += torch.mean(torch.abs(outputs - labels)).item()
        mae /= len(test_loader)
        test_maes.append(mae)
        print(f"📊 测试集 MAE: {mae:.4f}")


    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/vit_regressor.pth")
    print("✅ 模型已保存到 checkpoints/vit_regressor.pth")

    pd.DataFrame({
        "epoch": list(range(1, epochs+1)),
        "train_loss": train_losses,
        "test_mae": test_maes
    }).to_csv("training_log_vit.csv", index=False, encoding="utf-8-sig")
    print("📊 训练日志已保存到 training_log_vit.csv")
