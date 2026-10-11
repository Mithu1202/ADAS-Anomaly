import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm
import albumentations as A

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "data/road_segmentation"
BATCH_SIZE = 8
EPOCHS = 40
LR = 1e-3
IMG_SIZE = (384, 384)

train_aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.RandomGamma(p=0.5),
    A.GaussNoise(p=0.3),
    A.MotionBlur(blur_limit=5, p=0.3),
    A.CLAHE(p=0.3)
])


class RoadDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.img_dir = os.path.join(DATA_ROOT, "images", split)
        self.mask_dir = os.path.join(DATA_ROOT, "masks", split)
        self.files = sorted(os.listdir(self.img_dir))

        if split == "train":
            self.aug = train_aug
        else:
            self.aug = None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]

        img = cv2.imread(os.path.join(self.img_dir, name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE)

        mask = cv2.imread(os.path.join(self.mask_dir, name), 0)
        mask = cv2.resize(mask, IMG_SIZE)

        if self.aug is not None:
            augmented = self.aug(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]

        mask = (mask > 128).astype(np.float32)

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0)

        return img, mask

class SimpleFastSCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, 2),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 2, 2),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, 2, 2)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return torch.sigmoid(x)

def dice_loss(pred, target, smooth=1.):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - ((2.0 * intersection + smooth) /
                (pred.sum() + target.sum() + smooth))

def train():
    model = SimpleFastSCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    bce = nn.BCELoss()

    train_loader = DataLoader(
        RoadDataset("train"),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        RoadDataset("val"),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

            preds = model(imgs)
            loss = bce(preds, masks) + dice_loss(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        model.eval()

        val_loss = 0

        with torch.no_grad():

            for imgs, masks in val_loader:

                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

                preds = model(imgs)

                loss = bce(preds, masks) + dice_loss(preds, masks)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            os.makedirs("models/road_segmenter", exist_ok=True)

            torch.save(
                model.state_dict(),
                "models/road_segmenter/best.pth"
            )

            print("Best model updated.")

    print("Training finished.")


if __name__ == "__main__":
    train()
