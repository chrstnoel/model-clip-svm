"""
admin_svm_trainer.py
====================
Modul terpisah khusus untuk melatih & memperbarui model SVM 512-dimensi
berdasarkan input produk + kategori dari Admin.

Berbeda dengan Alur 1 (auto-categorization), modul ini TIDAK menebak kategori,
melainkan BELAJAR dari produk baru dan kategori yang sudah ditentukan oleh Admin
(misal: Admin menginput foto Laptop ke kategori 'Electronics & Gadgets'),
sehingga SVM langsung mengenali pola vektor 512-dim produk baru tersebut saat
User melakukan Search by Image.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from typing import List, Dict, Any, Optional


class AdminSVMTrainer:
    """Trainer mandiri untuk SVM Visual 512-dimensi (sejalan dengan vektor CLIP)."""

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
    ) -> Dict[str, Any]:
        """
        Melatih ulang SVM 512-dimensi menggunakan seluruh vektor visual katalog
        beserta label kategori (termasuk produk baru yang diinput Admin).
        """
        start_t = time.time()

        # Konversi nama kategori ke indeks integer sesuai cat2idx
        y = np.array([cat2idx[c] for c in category_labels], dtype=np.int64)
        X = np.asarray(embeddings_512, dtype=np.float32)

        svm_512 = SVC(
            kernel="rbf",
            C=2.0,
            probability=True,
            random_state=42,
        )
        svm_512.fit(X, y)

        bundle = {
            "model": svm_512,
            "categories": categories,
            "cat2idx": cat2idx,
            "idx2cat": idx2cat,
            "dim": 512,
            "total_samples": len(y),
        }

        if save:
            os.makedirs(os.path.dirname(self.svm_512_path), exist_ok=True)
            joblib.dump(bundle, self.svm_512_path)

        elapsed = round(time.time() - start_t, 2)
        bundle["train_time_sec"] = elapsed
        return bundle


if __name__ == "__main__":
    # Inisialisasi awal SVM 512-dimensi dari cache vektor katalog 3400 + manifest_3400.csv
    base_dir = os.path.dirname(os.path.abspath(__file__))
    manifest_path = os.path.join(base_dir, "data", "manifest_3400.csv")
    cache_vis_path = os.path.join(base_dir, "data", "catalog_visual_embeddings_3400.npy")
    svm_1024_path = os.path.join(base_dir, "models", "svm_multimodal_large_17cat.joblib")

    if not os.path.exists(cache_vis_path):
        raise FileNotFoundError(
            f"Cache {cache_vis_path} belum ada. Jalankan server/pipeline dengan preload 3400 terlebih dahulu."
        )

    print("[*] Memuat manifest & cache vektor visual 512-dim...")
    df = pd.read_csv(manifest_path)
    X_vis = np.load(cache_vis_path)
    ref_bundle = joblib.load(svm_1024_path)

    categories = ref_bundle["categories"]
    cat2idx = ref_bundle["cat2idx"]
    idx2cat = ref_bundle["idx2cat"]

    trainer = AdminSVMTrainer()
    print(f"[*] Melatih SVM Visual 512-dimensi pada {len(X_vis)} produk...")
    res = trainer.train(
        embeddings_512=X_vis,
        category_labels=df["clean_category"].astype(str).tolist(),
        categories=categories,
        cat2idx=cat2idx,
        idx2cat=idx2cat,
        save=True,
    )
    print(f"[✓] SVM 512-dimensi selesai dilatih dalam {res['train_time_sec']}s -> {trainer.svm_512_path}")
