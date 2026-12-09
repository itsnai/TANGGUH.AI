"""Prediksi tingkat kerusakan bangunan dari satu foto menggunakan CNN MobileNetV2 (3 kelas).

Hasil = REKOMENDASI AWAL (Rusak Ringan / Rusak Sedang / Rusak Berat), bukan keputusan resmi.
Keputusan akhir (termasuk kategori Hanyut / Hilang) selalu ditetapkan oleh verifikator manusia.
"""
from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config

warnings.filterwarnings("ignore")

CONFIDENCE_MIN = 0.60
INPUT_WIDTH = 256
INPUT_HEIGHT = 160

# Pemetaan label classes.json -> kunci internal aplikasi (dipakai SEVERITY_RANK & config.KATEGORI)
LABEL_TO_INTERNAL = {
    "rusak ringan": "ringan",
    "ringan": "ringan",
    "rusak sedang": "sedang",
    "sedang": "sedang",
    "rusak berat": "berat",
    "berat": "berat",
}

DEFAULT_CLASSES = ["Rusak Ringan", "Rusak Sedang", "Rusak Berat"]


def _to_internal_label(raw_label: str) -> str:
    return LABEL_TO_INTERNAL.get(str(raw_label).strip().lower(), str(raw_label).strip().lower())


def _load_classes() -> list[str]:
    classes_path = config.CLASSES_PATH
    if classes_path.exists():
        try:
            raw = json.loads(classes_path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and raw:
                return [_to_internal_label(c) for c in raw]
        except Exception:
            pass
    return [_to_internal_label(c) for c in DEFAULT_CLASSES]


@lru_cache(maxsize=1)
def _load():
    """Memuat model MobileNetV2 (.keras) sekali saat startup.

    Mengembalikan None bila berjalan di Vercel, file model tidak ada, atau TensorFlow tidak terpasang.
    """
    if getattr(config, "IS_VERCEL", False):
        return None

    model_path = config.MODEL_PATH
    if not model_path.exists():
        return None

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(str(model_path), compile=False)
        classes = _load_classes()
        return model, classes, CONFIDENCE_MIN
    except Exception:
        return None


def model_available() -> bool:
    return _load() is not None


def get_model_info() -> dict:
    loaded = _load()
    if loaded is None:
        return {"status": "unavailable", "classes": [], "class_count": 0}
    _model, classes, conf_min = loaded
    return {
        "status": "ready",
        "name": "MobileNetV2 (CNN, fine-tuned)",
        "architecture": "MobileNetV2 (CNN, fine-tuned) - input 160x256 RGB (0-255 float32)",
        "classes": classes,
        "class_count": len(classes),
        "confidence_min": conf_min,
        "input_size": [INPUT_HEIGHT, INPUT_WIDTH, 3],
    }


def predict_image(path) -> dict:
    if not path or not Path(path).exists():
        return {
            "status": "error",
            "label": None,
            "confidence": None,
            "probs": {},
            "classes": [],
            "note": "File foto tidak ditemukan.",
        }

    # Validasi integritas gambar & resize (PIL memakai urutan lebar, tinggi = 256, 160)
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path).convert("RGB").resize((INPUT_WIDTH, INPUT_HEIGHT))
    except Exception:
        return {
            "status": "error",
            "label": None,
            "confidence": None,
            "probs": {},
            "classes": [],
            "note": "File foto tidak valid atau rusak.",
        }

    loaded = _load()
    if loaded is None:
        return {
            "status": "model_tidak_tersedia",
            "label": None,
            "confidence": None,
            "probs": {},
            "classes": [],
            "note": "Model AI belum terpasang atau tidak tersedia. Klasifikasi dilakukan manual oleh petugas.",
        }

    model, classes, conf_min = loaded
    try:
        # Nilai piksel mentah 0-255 (float32), tanpa dibagi 255 dan tanpa preprocess_input
        arr = np.asarray(img, dtype=np.float32)
        batch = np.expand_dims(arr, axis=0)  # (1, 160, 256, 3)

        preds = model.predict(batch, verbose=0)
        probs = np.asarray(preds[0], dtype=np.float64)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        label = classes[idx]

        status = "ok" if conf >= conf_min else "tidak_yakin"
        note = (
            "Rekomendasi AI MobileNetV2 (3 kelas: Rusak Ringan, Rusak Sedang, Rusak Berat). "
            "Verifikator menetapkan keputusan akhir."
            if status == "ok"
            else f"Keyakinan model rendah ({round(conf * 100)}% < {round(conf_min * 100)}%). Perlu pemeriksaan khusus oleh petugas."
        )

        return {
            "status": status,
            "label": label,
            "confidence": conf,
            "probs": {c: float(v) for c, v in zip(classes, probs)},
            "classes": classes,
            "note": note,
        }
    except Exception as e:
        return {
            "status": "error",
            "label": None,
            "confidence": None,
            "probs": {},
            "classes": [],
            "note": f"Gagal memproses prediksi gambar ({type(e).__name__}).",
        }
