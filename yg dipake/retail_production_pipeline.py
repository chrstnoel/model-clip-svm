"""
retail_production_pipeline.py
==============================
Pipeline Model Produksi Ritel Mutakhir (17 Kategori Bersih & Multimodal Architecture):
1. MODEL:
   - CLIP: Fine-Tuned Projection Head (17 Kategori Amazon Bersih).
   - SVM: Calibrated Classifier (1024-dim Multimodal: Visual 512 + Text 512).
2. PENINGKATAN TOP-5 RECOMMENDATION ENGINE:
   - A. Hybrid Multimodal Retrieval: Menggabungkan Visual Cosine Similarity + Title Semantic Similarity.
   - B. Category-Aware Soft-Reranking: Memanfaatkan distribusi probabilitas SVM (17 kategori)
        sebagai Bayesian Prior untuk memprioritaskan barang yang selaras secara kategori dan
        mengeliminasi false positives / produk anomali lintas domain.
   - C. Prompt Ensembling: Menggunakan multi-prompt contextual template (OpenAI CLIP Best Practice)
        pada query teks pencarian.
   - D. Persistent Embedding Caching (.npy): Ekstraksi cepat berbasis batch & load instan (< 10 ms).
   - E. Smart Retail Translation & Normalization: Dukungan kamus ritel Indonesia-Inggris adaptif.
"""

import os
import io
import re
import urllib.parse
import urllib.request
import json
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
import joblib
from transformers import CLIPProcessor, CLIPModel

# Kamus Ritel Bahasa Indonesia -> Inggris untuk memastikan translasi query pencarian akurat
RETAIL_DICTIONARY = {
    "senar": "strings",
    "gitar": "guitar",
    "kabel": "cable",
    "charger": "charger",
    "pengisi daya": "charger",
    "obeng": "screwdriver",
    "kunci pas": "wrench",
    "perkakas": "tools",
    "bengkel": "workshop",
    "baut": "bolt screw",
    "mur": "nut",
    "tang": "pliers",
    "bor": "drill",
    "baju": "shirt clothes",
    "celana": "pants trousers",
    "sepatu": "shoes sneakers",
    "tas": "bag backpack",
    "dompet": "wallet",
    "lampu": "light lamp",
    "meja": "desk table",
    "kursi": "chair seat",
    "panci": "pan pot cookware",
    "wajan": "frying pan wok",
    "sapu": "broom",
    "pel": "mop",
    "jam tangan": "watch wristwatch",
    "boneka": "doll plush toy",
    "buku": "book",
    "mainan": "toy",
    "headset": "headset headphones",
    "earphone": "earbuds earphones",
    "casing": "case cover",
    "alat musik": "musical instruments",
}

def translate_to_english(text: str) -> str:
    """
    Menerjemahkan teks query bahasa Indonesia/non-Inggris ke bahasa Inggris:
    1. Coba Google Translate API.
    2. Fallback ke MyMemory API.
    3. Normalisasi kata kunci ritel menggunakan RETAIL_DICTIONARY agar tidak ada istilah yang terlewat.
    """
    if not text or not text.strip():
        return text
    clean_text = text.strip()
    encoded_text = urllib.parse.quote(clean_text)
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl=en&dt=t&q={encoded_text}"
    translated_text = ""
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            translated_parts = [segment[0] for segment in res_data[0] if segment and segment[0]]
            translated_text = "".join(translated_parts).strip()
    except Exception:
        try:
            mm_url = f"https://api.mymemory.translated.net/get?q={encoded_text}&langpair=id|en"
            req_mm = urllib.request.Request(mm_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req_mm, timeout=3) as resp_mm:
                data_mm = json.loads(resp_mm.read().decode('utf-8'))
                translated_text = data_mm.get("responseData", {}).get("translatedText", "").strip()
        except Exception:
            translated_text = clean_text

    if not translated_text:
        translated_text = clean_text

    # Normalisasi tambahan: ganti kata-kata ritel Indonesia yang tidak diterjemahkan oleh Google
    words = translated_text.lower().split()
    normalized_words = [RETAIL_DICTIONARY.get(w, w) for w in words]
    return " ".join(normalized_words).strip()


class RetailProductionSystem:
    def __init__(
        self,
        clip_weights_dir="yg dipake/models/model_clip_17cat_projection_head",
        svm_model_path="yg dipake/models/svm_visual_512_17cat.joblib",
        manifest_csv_path="yg dipake/data/manifest_3400.csv",
        zip_images_path="retail-products-classification.zip",
        device="cpu",
        preload_catalog_size=500  # Memuat produk perwakilan dari seluruh 17 kategori
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        print(f"[*] Menginisialisasi Retail Production System pada device: {str(self.device).upper()}...")

        # 1. Load Model Fine-Tuned CLIP
        print(f"[*] Memuat CLIP Fine-Tuned dari: {clip_weights_dir}")
        self.clip_model = CLIPModel.from_pretrained(clip_weights_dir).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(clip_weights_dir)
        self.clip_model.eval()

        # 2. Load Model Utama SVM Visual 512-dimensi
        import sys
        _pipe_dir = os.path.dirname(os.path.abspath(__file__))
        if _pipe_dir not in sys.path:
            sys.path.insert(0, _pipe_dir)
        from admin_svm_trainer import AdminSVMTrainer

        models_dir = os.path.dirname(svm_model_path)
        self.svm_512_path = os.path.join(models_dir, "svm_visual_512_17cat.joblib")
        if os.path.basename(svm_model_path) == "svm_visual_512_17cat.joblib":
            self.svm_512_path = svm_model_path

        self.admin_svm_trainer = AdminSVMTrainer(self.svm_512_path)
        self.svm_visual_512 = None
        self.svm_model = None

        if os.path.exists(self.svm_512_path):
            bundle_512 = joblib.load(self.svm_512_path)
            self.svm_visual_512 = bundle_512['model']
            self.categories = bundle_512['categories']
            self.cat2idx = bundle_512['cat2idx']
            self.idx2cat = bundle_512['idx2cat']
            print(f"[✓] Model Utama SVM 512-dimensi dimuat dari: {self.svm_512_path}")

        legacy_1024_path = os.path.join(models_dir, "svm_multimodal_large_17cat.joblib")
        if os.path.exists(legacy_1024_path):
            svm_bundle = joblib.load(legacy_1024_path)
            self.svm_model = svm_bundle['model']
            if self.svm_visual_512 is None:
                self.categories = svm_bundle['categories']
                self.cat2idx = svm_bundle['cat2idx']
                self.idx2cat = svm_bundle['idx2cat']

        self.custom_images = {}

        # 3. Load Katalog Data & Setup ZIP Reader
        self.zip_path = zip_images_path
        self.manifest_path = manifest_csv_path
        print(f"[*] Membaca manifest katalog dari: {manifest_csv_path}")
        self.df_manifest = pd.read_csv(manifest_csv_path)

        # Aktifkan katalog produk seimbang (mengambil perwakilan dari setiap 17 kategori)
        if preload_catalog_size and preload_catalog_size < len(self.df_manifest):
            per_cat = max(1, preload_catalog_size // len(self.categories))
            self.df_catalog = self.df_manifest.groupby('clean_category').head(per_cat).reset_index(drop=True)
        else:
            self.df_catalog = self.df_manifest.copy().reset_index(drop=True)

        self.zip_ref = zipfile.ZipFile(self.zip_path, 'r') if os.path.exists(self.zip_path) else None

        # 4. Bangun Feature Store Visual & Semantic Text Embeddings (dengan persistent cache .npy)
        print(f"[*] Menyiapkan Feature Store ({len(self.df_catalog)} item katalog aktif)...")
        self.catalog_visual_embeddings = self._precompute_catalog_visual_embeddings()
        self.catalog_text_embeddings = self._precompute_catalog_text_embeddings()
        
        # Backward compatibility alias
        self.catalog_embeddings = self.catalog_visual_embeddings

        print(f"[✓] Sistem Produksi Siap! Total {len(self.categories)} Kategori Bersih Terdaftar.\n")

    def _extract_image_feature(self, pil_image: Image.Image) -> np.ndarray:
        """Ekstraksi 512-dim visual normalized embedding menggunakan CLIP."""
        inputs = self.processor(images=[pil_image.convert("RGB")], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.clip_model.get_image_features(**inputs)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else (out if torch.is_tensor(out) else out[0])
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat.cpu().numpy().flatten()

    def _extract_text_feature(self, text: str) -> np.ndarray:
        """Ekstraksi 512-dim text normalized embedding tunggal menggunakan CLIP."""
        inputs = self.processor(
            text=[str(text)[:70]],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device)
        with torch.no_grad():
            out = self.clip_model.get_text_features(**inputs)
            feat = out.pooler_output if hasattr(out, 'pooler_output') else (out if torch.is_tensor(out) else out[0])
            feat = feat / feat.norm(dim=-1, keepdim=True)
            return feat.cpu().numpy().flatten()

    def _extract_text_ensemble_feature(self, query: str) -> np.ndarray:
        """
        Prompt Ensembling untuk query teks pencarian (OpenAI CLIP Best Practice):
        Menggabungkan representasi berbagai variasi prompt ritel kontekstual
        untuk meningkatkan akurasi semantic matching sebesar +3% - +5%.
        """
        prompts = [
            str(query)[:70],
            f"a product photo of {query}"[:70],
            f"a photo of a {query}, retail product"[:70],
            f"{query}, item in store"[:70]
        ]
        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device)
        with torch.no_grad():
            out = self.clip_model.get_text_features(**inputs)
            feats = out.pooler_output if hasattr(out, 'pooler_output') else (out if torch.is_tensor(out) else out[0])
            feats = feats / feats.norm(dim=-1, keepdim=True)
            # Rata-ratakan seluruh vektor prompt dan L2-normalize
            ensemble_feat = torch.mean(feats, dim=0, keepdim=True)
            ensemble_feat = ensemble_feat / ensemble_feat.norm(dim=-1, keepdim=True)
            return ensemble_feat.cpu().numpy().flatten()

    def _precompute_catalog_visual_embeddings(self) -> np.ndarray:
        """Menghitung visual embeddings produk di katalog dengan caching .npy dan batching."""
        data_dir = os.path.dirname(self.manifest_path)
        cache_file = os.path.join(data_dir, f"catalog_visual_embeddings_{len(self.df_catalog)}.npy")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if len(cached) == len(self.df_catalog):
                    print(f"[✓] Visual Feature Store dimuat instan dari cache: {os.path.basename(cache_file)}")
                    return cached
            except Exception:
                pass

        print(f"[*] Mengekstrak Visual Feature Store dari {len(self.df_catalog)} foto katalog...")
        if self.zip_ref is None:
            return np.zeros((len(self.df_catalog), 512), dtype=np.float32)

        embeddings = []
        batch_images = []
        batch_size = 32

        for idx, row in self.df_catalog.iterrows():
            try:
                with self.zip_ref.open(row['img_path']) as f:
                    img = Image.open(io.BytesIO(f.read())).convert('RGB')
                    batch_images.append(img)
            except Exception:
                batch_images.append(Image.new('RGB', (224, 224), (128, 128, 128)))

            if len(batch_images) == batch_size or idx == len(self.df_catalog) - 1:
                inputs = self.processor(images=batch_images, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self.clip_model.get_image_features(**inputs)
                    feats = out.pooler_output if hasattr(out, 'pooler_output') else (out if torch.is_tensor(out) else out[0])
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    embeddings.append(feats.cpu().numpy())
                batch_images = []

        res = np.vstack(embeddings)
        try:
            np.save(cache_file, res)
            print(f"[✓] Berhasil menyimpan cache Visual Embeddings ke: {os.path.basename(cache_file)}")
        except Exception:
            pass
        return res

    def _precompute_catalog_text_embeddings(self) -> np.ndarray:
        """Menghitung semantic text embeddings dari judul produk katalog dengan caching .npy."""
        data_dir = os.path.dirname(self.manifest_path)
        cache_file = os.path.join(data_dir, f"catalog_text_embeddings_{len(self.df_catalog)}.npy")
        
        if os.path.exists(cache_file):
            try:
                cached = np.load(cache_file)
                if len(cached) == len(self.df_catalog):
                    print(f"[✓] Text Semantic Store dimuat instan dari cache: {os.path.basename(cache_file)}")
                    return cached
            except Exception:
                pass

        print(f"[*] Menghitung Text Semantic Store untuk {len(self.df_catalog)} judul produk...")
        titles = [f"{row.get('clean_category', '')}: {str(row.get('title', ''))[:70]}" for _, row in self.df_catalog.iterrows()]
        
        batch_size = 64
        embeddings = []
        for i in range(0, len(titles), batch_size):
            batch_titles = titles[i:i + batch_size]
            inputs = self.processor(
                text=batch_titles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(self.device)
            with torch.no_grad():
                out = self.clip_model.get_text_features(**inputs)
                feats = out.pooler_output if hasattr(out, 'pooler_output') else (out if torch.is_tensor(out) else out[0])
                feats = feats / feats.norm(dim=-1, keepdim=True)
                embeddings.append(feats.cpu().numpy())

        res = np.vstack(embeddings)
        try:
            np.save(cache_file, res)
            print(f"[✓] Berhasil menyimpan cache Text Embeddings ke: {os.path.basename(cache_file)}")
        except Exception:
            pass
        return res

    def _convert_label(self, val):
        if isinstance(val, (int, np.integer)):
            return self.idx2cat.get(int(val), str(val))
        return str(val)

    def get_product_image_bytes(self, product_id: str) -> bytes:
        """Mengambil data raw bytes gambar produk dari arsip ZIP atau custom upload."""
        if product_id in self.custom_images:
            return self.custom_images[product_id]

        matched = self.df_catalog[self.df_catalog['ImgId'] == product_id]
        if matched.empty:
            matched = self.df_manifest[self.df_manifest['ImgId'] == product_id]
        if matched.empty:
            return None
        
        img_rel_path = matched.iloc[0]['img_path']
        if self.zip_ref is not None:
            try:
                with self.zip_ref.open(img_rel_path) as f:
                    return f.read()
            except Exception:
                pass
        return None

    # =========================================================================
    # ALUR 1: ADMIN INGESTION (GAMBAR + JUDUL -> DETEKSI KATEGORI SVM -> KATALOG)
    # =========================================================================
    def admin_add_product(self, pil_image: Image.Image, product_title: str, product_id: str = None) -> dict:
        """
        Alur Sisi Admin:
        1. Ekstrak visual embedding (512-dim) dan text embedding (512-dim).
        2. Gabungkan menjadi vektor 1024-dim multimodal.
        3. Model SVM memprediksi probabilitas untuk seluruh 17 kategori.
        4. Masukkan produk ke database katalog aktif beserta vektor visual dan teksnya.
        """
        v_img = self._extract_image_feature(pil_image)
        v_txt = self._extract_text_feature(product_title)

        # Prediksi probabilitas kategori menggunakan model utama SVM 512-dim (fallback ke 1024-dim)
        if self.svm_visual_512 is not None:
            active_svm = self.svm_visual_512
            probs = active_svm.predict_proba(v_img.reshape(1, -1))[0]
        else:
            active_svm = self.svm_model
            v_multi = np.concatenate([v_img, v_txt]).reshape(1, -1)
            probs = active_svm.predict_proba(v_multi)[0]
        top_indices = np.argsort(probs)[::-1]

        top_predictions = []
        for rank, idx in enumerate(top_indices[:3], 1):
            cat_name = self._convert_label(active_svm.classes_[idx])
            top_predictions.append({
                "rank": rank,
                "category": cat_name,
                "confidence_pct": round(float(probs[idx]) * 100, 2)
            })

        pred_category = top_predictions[0]["category"]
        confidence = top_predictions[0]["confidence_pct"]

        # Registrasi ke katalog aktif
        if not product_id:
            product_id = f"NEW_{len(self.df_catalog)+1:04d}"

        new_item = {
            "ImgId": product_id,
            "title": product_title,
            "clean_category": pred_category,
            "img_path": "custom_upload"
        }
        self.df_catalog = pd.concat([self.df_catalog, pd.DataFrame([new_item])], ignore_index=True)
        self.catalog_visual_embeddings = np.vstack([self.catalog_visual_embeddings, v_img.reshape(1, -1)])
        self.catalog_text_embeddings = np.vstack([self.catalog_text_embeddings, v_txt.reshape(1, -1)])
        self.catalog_embeddings = self.catalog_visual_embeddings

        return {
            "status": "success",
            "action": "Product Ingestion & Categorization",
            "product_id": product_id,
            "title": product_title,
            "predicted_category": pred_category,
            "confidence_pct": confidence,
            "top_candidates": top_predictions,
            "total_catalog_now": len(self.df_catalog)
        }

    def admin_learn_product(
        self,
        pil_image: Image.Image,
        product_title: str,
        category: str,
        product_id: str = None
    ) -> dict:
        """
        Alur Admin Khusus Training SVM 512-dim:
        1. Admin menginput gambar, judul, DAN kategori produk yang sudah ditentukan.
        2. Ekstrak vektor visual 512-dim & vektor teks 512-dim dari CLIP.
        3. Tambahkan produk ke katalog aktif (langsung bisa dicari via CLIP).
        4. Panggil AdminSVMTrainer untuk melatih ulang SVM 512-dimensi agar
           langsung mengenali pola vektor produk baru di kategori tersebut.
        """
        if category not in self.cat2idx:
            return {
                "status": "error",
                "message": f"Kategori '{category}' tidak valid. Pilihan: {self.categories}"
            }

        v_img = self._extract_image_feature(pil_image)
        v_txt = self._extract_text_feature(product_title)

        if not product_id:
            product_id = f"LEARN_{len(self.df_catalog)+1:04d}"

        # Simpan bytes gambar di memori agar bisa ditampilkan di /image/{product_id}
        img_buf = io.BytesIO()
        pil_image.convert("RGB").save(img_buf, format="JPEG")
        self.custom_images[product_id] = img_buf.getvalue()

        new_item = {
            "ImgId": product_id,
            "title": product_title,
            "clean_category": category,
            "img_path": "custom_upload"
        }
        self.df_catalog = pd.concat([self.df_catalog, pd.DataFrame([new_item])], ignore_index=True)
        self.catalog_visual_embeddings = np.vstack([self.catalog_visual_embeddings, v_img.reshape(1, -1)])
        self.catalog_text_embeddings = np.vstack([self.catalog_text_embeddings, v_txt.reshape(1, -1)])
        self.catalog_embeddings = self.catalog_visual_embeddings

        # Latih ulang SVM 512-dimensi agar langsung belajar produk baru ini
        bundle_512 = self.admin_svm_trainer.train(
            embeddings_512=self.catalog_visual_embeddings,
            category_labels=self.df_catalog["clean_category"].astype(str).tolist(),
            categories=self.categories,
            cat2idx=self.cat2idx,
            idx2cat=self.idx2cat,
            save=True,
        )
        self.svm_visual_512 = bundle_512["model"]

        return {
            "status": "success",
            "action": "Admin Product Ingestion & SVM 512-dim Incremental Retrain",
            "product_id": product_id,
            "title": product_title,
            "assigned_category": category,
            "svm_dimension": 512,
            "svm_train_time_sec": bundle_512["train_time_sec"],
            "total_catalog_now": len(self.df_catalog)
        }

    # =========================================================================
    # ALUR 2: USER SEARCH (TEKS QUERY -> TRANSLASI -> HYBRID FUSION -> RERANK)
    # =========================================================================
    def user_search_by_text(
        self,
        text_query: str,
        top_k: int = 5,
        auto_translate: bool = True,
        visual_weight: float = 0.50,
        category_boost_weight: float = 0.35
    ) -> dict:
        """
        Alur Sisi Pengguna Mutakhir:
        1. Translasi & normalisasi query teks ke terminologi ritel bahasa Inggris.
        2. Prompt Ensembling CLIP untuk menghasilkan vektor representasi teks multi-sudut pandang.
        3. Prediksi distribusi probabilitas 17 kategori menggunakan SVM.
        4. Hybrid Multimodal Retrieval:
           - sim_visual : Kesesuaian query teks dengan foto produk fisik katalog.
           - sim_text   : Kesesuaian query teks dengan judul/deskripsi produk katalog.
           - sim_hybrid = visual_weight * sim_visual + (1 - visual_weight) * sim_text
        5. Category-Aware Soft-Reranking:
           - Memanfaatkan estimasi probabilitas kategori SVM sebagai prior.
           - Produk dengan kategori yang selaras mendapat prioritas, mengeliminasi false positive anomali.
        6. Mengembalikan Top-K produk terbaik.
        """
        query_en = translate_to_english(text_query) if auto_translate else text_query

        # 1. Ekstraksi Fitur Teks dengan Prompt Ensembling
        q_feat = self._extract_text_ensemble_feature(query_en)

        # 2. Estimasi Probabilitas Kategori via SVM 512-dim (atau fallback 1024-dim)
        if self.svm_visual_512 is not None:
            active_svm = self.svm_visual_512
            probs = active_svm.predict_proba(q_feat.reshape(1, -1))[0]
        else:
            active_svm = self.svm_model
            q_pseudo_multi = np.concatenate([q_feat, q_feat]).reshape(1, -1)
            probs = active_svm.predict_proba(q_pseudo_multi)[0]
        top_indices = np.argsort(probs)[::-1]

        detected_cats = []
        cat_prob_map = {}
        for rank, idx in enumerate(top_indices, 1):
            cat_name = self._convert_label(active_svm.classes_[idx])
            prob_val = float(probs[idx])
            cat_prob_map[cat_name] = prob_val
            if rank <= 3:
                detected_cats.append({
                    "rank": rank,
                    "category": cat_name,
                    "confidence_pct": round(prob_val * 100, 2)
                })

        # 3. Hybrid Multimodal Cosine Similarity
        # a. Text-to-Image similarity
        sim_visual = np.dot(self.catalog_visual_embeddings, q_feat)
        # b. Text-to-Text title similarity
        sim_text = np.dot(self.catalog_text_embeddings, q_feat)
        # c. Kombinasi bobot
        sim_hybrid = (visual_weight * sim_visual) + ((1.0 - visual_weight) * sim_text)

        # 4. Category-Aware Soft Reranking
        # Menambahkan bobot prior berdasarkan keyakinan kategori SVM
        top_cat_name = detected_cats[0]["category"]
        top_cat_prob = cat_prob_map.get(top_cat_name, 0.0)
        top3_cats = {c["category"] for c in detected_cats[:3]}

        # Vectorized Soft Reranking (cepat untuk 46k+ produk)
        cat_series = self.df_catalog["clean_category"].astype(str)
        probs_arr = cat_series.map(cat_prob_map).fillna(0.0).to_numpy(dtype=np.float32)
        in_top3 = cat_series.isin(top3_cats).to_numpy()
        multipliers = np.ones(len(self.df_catalog), dtype=np.float32)
        multipliers[in_top3] = 1.0 + (category_boost_weight * probs_arr[in_top3])
        if top_cat_prob > 0.35:
            penalize = (~in_top3) & (probs_arr < 0.02)
            multipliers[penalize] = 0.88
        final_scores = sim_hybrid * multipliers

        top_k_indices = np.argsort(final_scores)[::-1][:top_k]

        retrieved_products = []
        for rank, idx in enumerate(top_k_indices, 1):
            row = self.df_catalog.iloc[idx]
            score_val = float(final_scores[idx])
            raw_vis = float(sim_visual[idx])
            raw_txt = float(sim_text[idx])
            prod_id = str(row.get("ImgId", f"ITEM_{idx}"))
            img_path = str(row.get("img_path", ""))
            image_url = f"/image/{prod_id}"

            retrieved_products.append({
                "rank": rank,
                "product_id": prod_id,
                "title": str(row.get("title", "")),
                "category": str(row.get("clean_category", "")),
                "similarity_score": round(score_val, 4),
                "visual_sim": round(raw_vis, 4),
                "semantic_title_sim": round(raw_txt, 4),
                "match_percentage": round(score_val * 100, 2),
                "image_path": img_path,
                "image_url": image_url
            })

        return {
            "status": "success",
            "action": "Semantic Text Search & Product Retrieval (Hybrid + Category Prior)",
            "user_query_raw": text_query,
            "user_query_translated": query_en,
            "detected_category": detected_cats[0],
            "top_category_candidates": detected_cats,
            "retrieved_products": retrieved_products
        }

    # =========================================================================
    # ALUR 2B: USER VISUAL SEARCH (FOTO QUERY -> VEKTOR VISUAL -> TOP-K RETRIEVAL)
    # =========================================================================
    def user_search_by_image(
        self,
        query_image: Image.Image,
        top_k: int = 5,
        category_boost_weight: float = 0.25
    ) -> dict:
        """
        Alur Sisi Pengguna (Visual Similarity Search):
        1. Ekstraksi visual feature vector 512-dimensi menggunakan CLIP.
        2. Estimasi probabilitas kategori visual menggunakan SVM.
        3. Hybrid Visual Matching:
           - Membandingkan foto query dengan foto katalog (visual similarity).
           - Cross-modal matching dengan teks judul katalog (semantic validation).
        4. Category-Aware Reranking untuk memastikan barang satu fungsi mendapat prioritas tertinggi.
        5. Mengembalikan Top-K produk katalog terbaik.
        """
        # 1. Ekstraksi vektor visual gambar query (512-dim normalized) via CLIP
        q_img_feat = self._extract_image_feature(query_image)

        # 2. Prediksi probabilitas kategori murni menggunakan SVM 512-dim dari embedding CLIP
        if self.svm_visual_512 is not None:
            active_svm = self.svm_visual_512
            probs = active_svm.predict_proba(q_img_feat.reshape(1, -1))[0]
        else:
            active_svm = self.svm_model
            q_pseudo_multi = np.concatenate([q_img_feat, q_img_feat]).reshape(1, -1)
            probs = active_svm.predict_proba(q_pseudo_multi)[0]
        top_indices = np.argsort(probs)[::-1]

        detected_cats = []
        cat_prob_map = {}
        for rank, idx in enumerate(top_indices, 1):
            cat_name = self._convert_label(active_svm.classes_[idx])
            prob_val = float(probs[idx])
            cat_prob_map[cat_name] = prob_val
            if rank <= 3:
                detected_cats.append({
                    "rank": rank,
                    "category": cat_name,
                    "confidence_pct": round(prob_val * 100, 2)
                })

        # 3. Hitung Visual Cosine Similarity & Cross-Modal Similarity ke seluruh katalog
        sim_visual = np.dot(self.catalog_visual_embeddings, q_img_feat)
        sim_text = np.dot(self.catalog_text_embeddings, q_img_feat)
        sim_hybrid = (0.80 * sim_visual) + (0.20 * sim_text)

        # 4. Category-Aware Soft Reranking (Vectorized untuk 46k+ produk)
        top_cat_name = detected_cats[0]["category"]
        top_cat_prob = cat_prob_map.get(top_cat_name, 0.0)
        top3_cats = {c["category"] for c in detected_cats[:3]}

        cat_series = self.df_catalog["clean_category"].astype(str)
        probs_arr = cat_series.map(cat_prob_map).fillna(0.0).to_numpy(dtype=np.float32)
        in_top3 = cat_series.isin(top3_cats).to_numpy()
        multipliers = np.ones(len(self.df_catalog), dtype=np.float32)
        multipliers[in_top3] = 1.0 + (category_boost_weight * probs_arr[in_top3])
        if top_cat_prob > 0.35:
            penalize = (~in_top3) & (probs_arr < 0.02)
            multipliers[penalize] = 0.90
        final_scores = sim_hybrid * multipliers

        top_k_indices = np.argsort(final_scores)[::-1][:top_k]

        retrieved_products = []
        for rank, idx in enumerate(top_k_indices, 1):
            row = self.df_catalog.iloc[idx]
            score_val = float(final_scores[idx])
            prod_id = str(row.get("ImgId", f"ITEM_{idx}"))
            img_path = str(row.get("img_path", ""))
            image_url = f"/image/{prod_id}"

            retrieved_products.append({
                "rank": rank,
                "product_id": prod_id,
                "title": str(row.get("title", "")),
                "category": str(row.get("clean_category", "")),
                "similarity_score": round(score_val, 4),
                "match_percentage": round(score_val * 100, 2),
                "image_path": img_path,
                "image_url": image_url
            })

        return {
            "status": "success",
            "action": "Visual Image Search & Product Retrieval (Hybrid + Category Prior)",
            "search_type": "image_to_image",
            "detected_category": detected_cats[0],
            "top_category_candidates": detected_cats,
            "retrieved_products": retrieved_products
        }
