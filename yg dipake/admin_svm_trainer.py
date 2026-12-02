"""
admin_svm_trainer.py
====================
Modul terpisah untuk melatih & memperbarui model Deep Multi-Margin SVM 512-dimensi
(berbasis PyTorch Crammer-Singer / Weston-Watkins MultiMarginLoss + Privileged Alignment)
berdasarkan vektor visual 512-dimensi dari CLIP.

Kompatibel penuh dengan interface scikit-learn (.predict_proba, .predict, .classes_)
sehingga langsung bekerja di retail_production_pipeline.py dan endpoint /admin/learn-product.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Optional


class _MarginSVMNet(nn.Module):
    """Jaringan proyeksi non-linear + Multi-Margin SVM Classifier Head (512-dim input)."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 1024, num_classes: int = 17, dropout: float = 0.35):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj2 = nn.Sequential(
            nn.Linear(hidden_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )
        # Residual connection ke ruang 512-dim + Multi-Margin SVM Hyperplane
        self.svm_head = nn.Linear(in_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj2(self.proj1(x)) + x  # Residual 512-dim
        return F.normalize(h, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj2(self.proj1(x)) + x
        return self.svm_head(h)


class DeepMarginSVM512:
    """
    Wrapper kompatibel scikit-learn untuk Deep Multi-Margin SVM 512-dimensi.
    Menyediakan .classes_, .predict_proba(X), .predict(X), dan .score(X, y).
    """

    def __init__(
        self,
        num_classes: int = 17,
        hidden_dim: int = 1024,
        dropout: float = 0.35,
        temperature: float = 1.0,
    ):
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.temperature = temperature
        self.classes_ = np.arange(num_classes, dtype=np.int64)
        self.net = _MarginSVMNet(
            in_dim=512,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.net.eval()

    def predict_logits(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        self.net.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        outs = []
        with torch.no_grad():
            for i in range(0, len(X_arr), batch_size):
                bx = torch.from_numpy(X_arr[i : i + batch_size])
                logits = self.net(bx)
                outs.append(logits.numpy())
        return np.vstack(outs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X) / max(self.temperature, 1e-4)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        return self.classes_[np.argmax(logits, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(X)
        return float(np.mean(preds == np.asarray(y)))


class AdminSVMTrainer:
    """Trainer mandiri & incremental untuk SVM Visual 512-dimensi."""

    def __init__(self, svm_512_path: Optional[str] = None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.svm_512_path = svm_512_path or os.path.join(
            base_dir, "models", "svm_visual_512_17cat.joblib"
        )

    def train(
        self,
        embeddings_512: np.ndarray,
        category_labels: List[str],
        categories: List[str],
        cat2idx: Dict[str, int],
        idx2cat: Dict[int, str],
        save: bool = True,
        incremental_epochs: int = 6,
    ) -> Dict[str, Any]:
        """
        Memperbarui / melatih cepat DeepMarginSVM512 saat Admin menambahkan produk baru
        melalui /admin/learn-product. Jika bobot sebelumnya sudah ada, dilakukan
        fine-tuning cepat (incremental learning) dengan penekanan pada sampel terbaru
        agar selesai dalam beberapa detik tanpa melupakan pengetahuan lama (replay).
        """
        start_t = time.time()
        y_all = np.array([cat2idx[c] for c in category_labels], dtype=np.int64)
        X_all = np.asarray(embeddings_512, dtype=np.float32)

        model = None
        if os.path.exists(self.svm_512_path):
            try:
                old_bundle = joblib.load(self.svm_512_path)
                if isinstance(old_bundle.get("model"), DeepMarginSVM512):
                    model = old_bundle["model"]
            except Exception:
                model = None

        if model is None:
            model = DeepMarginSVM512(num_classes=len(categories))
            epochs = 18
            lr = 2e-3
            X_train, y_train = X_all, y_all
        else:
            # Incremental Replay: ambil sampel acak katalog lama + oversample produk terbaru Admin
            epochs = incremental_epochs
            lr = 5e-4
            rng = np.random.default_rng(42)
            n_replay = min(4096, len(X_all))
            replay_idx = rng.choice(len(X_all), size=n_replay, replace=False)
            # Oversample item terbaru (baris terakhir) 16x agar langsung kuat dikenali di kategorinya
            new_idx = np.full(16, len(X_all) - 1, dtype=np.int64)
            comb_idx = np.concatenate([replay_idx, new_idx])
            X_train, y_train = X_all[comb_idx], y_all[comb_idx]

        model.net.train()
        opt = torch.optim.AdamW(model.net.parameters(), lr=lr, weight_decay=1e-2)
        margin_loss = nn.MultiMarginLoss(margin=1.0)

        X_t = torch.from_numpy(X_train)
        y_t = torch.from_numpy(y_train)
        batch_size = 256
        n = len(X_t)

        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                if len(idx) < 2:
                    continue
                bx, by = X_t[idx], y_t[idx]
                opt.zero_grad()
                logits = model.net(bx)
                loss = F.cross_entropy(logits, by, label_smoothing=0.05) + 0.35 * margin_loss(logits, by)
                loss.backward()
                opt.step()

        model.net.eval()
        bundle = {
            "model": model,
            "categories": categories,
            "cat2idx": cat2idx,
            "idx2cat": idx2cat,
            "dim": 512,
            "total_samples": len(y_all),
        }

        if save:
            os.makedirs(os.path.dirname(self.svm_512_path), exist_ok=True)
            joblib.dump(bundle, self.svm_512_path)

        bundle["train_time_sec"] = round(time.time() - start_t, 2)
        return bundle
