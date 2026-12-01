"""
train_clip_17cat.py
===================
Script training (fine-tuning) CLIP Projection Head untuk 17 kategori ritel
menggunakan dataset manifest_3400.csv (3.400 pasangan gambar & judul produk).

Catatan:
- Backbone Vision Transformer (ViT-B/32) & Text Transformer dibekukan (freeze).
- Hanya visual_projection & text_projection yang dilatih.
- Menggunakan Optimizer AdamW (lr=5e-5) dan Symmetric Contrastive Loss.
"""

import os
import zipfile
import io
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


class RetailCLIPDataset(Dataset):
    """Dataset pasangan gambar dan judul produk dari manifest CSV + ZIP/folder."""

    def __init__(self, df: pd.DataFrame, processor: CLIPProcessor, zip_path: str = None):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.zip_path = zip_path
        self.zip_file = zipfile.ZipFile(zip_path, "r") if (zip_path and os.path.exists(zip_path)) else None

    def __len__(self):
        return len(self.df)

    def _load_image(self, img_path: str) -> Image.Image:
        if self.zip_file is not None:
            try:
                with self.zip_file.open(img_path) as f:
                    return Image.open(io.BytesIO(f.read())).convert("RGB")
            except KeyError:
                pass
        if os.path.exists(img_path):
            return Image.open(img_path).convert("RGB")
        # Fallback gambar hitam jika file tidak ditemukan
        return Image.new("RGB", (224, 224), color=(0, 0, 0))

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = self._load_image(str(row["img_path"]))
        title = str(row["title"])
        return image, title


def collate_fn(batch, processor: CLIPProcessor):
    images, texts = zip(*batch)
    inputs = processor(
        text=list(texts),
        images=list(images),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    return inputs


def contrastive_loss(logits_per_image: torch.Tensor, logits_per_text: torch.Tensor) -> torch.Tensor:
    """Symmetric Contrastive Loss (CLIP standard)."""
    batch_size = logits_per_image.size(0)
    labels = torch.arange(batch_size, device=logits_per_image.device)
    loss_i = nn.CrossEntropyLoss()(logits_per_image, labels)
    loss_t = nn.CrossEntropyLoss()(logits_per_text, labels)
    return (loss_i + loss_t) / 2.0


def train_clip():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_path = os.path.join(base_dir, "data", "manifest_3400.csv")
    zip_path = os.path.join(base_dir, "..", "retail-products-classification.zip")
    output_dir = os.path.join(base_dir, "models", "model_clip_17cat_projection_head")

    # Hyperparameters
    model_name = "openai/clip-vit-base-patch32"
    batch_size = 32
    epochs = 5
    learning_rate = 5e-5
    weight_decay = 0.01

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Device: {device}")

    # 1. Load Model & Processor
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device)

    # 2. Freeze Backbone (hanya latih projection heads)
    for param in model.vision_model.parameters():
        param.requires_grad = False
    for param in model.text_model.parameters():
        param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[*] Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.2f}%)")

    # 3. Load Dataset
    df = pd.read_csv(manifest_path)
    dataset = RetailCLIPDataset(df=df, processor=processor, zip_path=zip_path)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    # 4. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(dataloader)
    )

    # 5. Training Loop
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for step, batch in enumerate(dataloader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = contrastive_loss(outputs.logits_per_image, outputs.logits_per_text)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch}/{epochs}] - Avg Contrastive Loss: {avg_loss:.4f}")

    # 6. Simpan Model
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"[✓] Model berhasil disimpan ke: {output_dir}")


if __name__ == "__main__":
    train_clip()
