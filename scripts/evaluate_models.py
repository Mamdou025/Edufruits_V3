#!/usr/bin/env python3
"""
Évalue chaque modèle de models/ sur le jeu de test fruits-360 et sur les vraies photos,
et enregistre les résultats dans models/<nom>.eval.json (lu par l'application Streamlit).

    python scripts/evaluate_models.py            # tous les modèles
    python scripts/evaluate_models.py models/edufruit_best_20250701_210941.h5
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "streamlit"))
import training_info as ti  # noqa: E402


def load(path):
    """Même prétraitement que l'application : RVB, 100×100, valeurs entre 0 et 1."""
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB").resize((100, 100), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def rel(path):
    return Path(path).resolve().relative_to(ti.REPO_ROOT).as_posix()


def evaluate(model_file):
    model = tf.keras.models.load_model(model_file, compile=False)
    paths, labels = [], []
    for k, fruit in enumerate(ti.CLASSES):
        for p in ti.image_paths("Test", fruit):
            paths.append(p)
            labels.append(k)
    x = np.stack([load(p) for p in paths])
    probs = model.predict(x, batch_size=256, verbose=0)
    pred = probs.argmax(1)
    y = np.array(labels)

    n = len(ti.CLASSES)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    mistakes = [{"path": rel(paths[i]), "true": ti.CLASSES[y[i]], "pred": ti.CLASSES[pred[i]],
                 "confidence": round(float(probs[i, pred[i]]), 4)}
                for i in np.flatnonzero(pred != y)]
    mistakes.sort(key=lambda m: -m["confidence"])

    real = []
    for path, fruit in ti.REAL_PHOTOS:
        p = model.predict(load(ti.REPO_ROOT / path)[None], verbose=0)[0]
        real.append({"path": path, "true": fruit, "pred": ti.CLASSES[int(p.argmax())],
                     "confidence": round(float(p.max()), 4)})

    result = {
        "model": Path(model_file).name,
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "classes": ti.CLASSES,
        "train_counts": {f: len(ti.image_paths("Training", f)) for f in ti.CLASSES},
        "test_counts": {f: int((y == k).sum()) for k, f in enumerate(ti.CLASSES)},
        "test_accuracy": round(float((pred == y).mean()), 4),
        "per_class_accuracy": {f: round(float(cm[k, k] / cm[k].sum()), 4) for k, f in enumerate(ti.CLASSES)},
        "confusion_matrix": cm.tolist(),
        "mistakes": mistakes,
        "real_photos": real,
    }
    out = ti.eval_path(model_file)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(r["pred"] == r["true"] for r in real)
    print(f"{out.name}: test {result['test_accuracy']:.2%} sur {len(y)} images, "
          f"{len(mistakes)} erreurs ; vraies photos {ok}/{len(real)}")


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(str(p) for p in ti.MODELS_DIR.glob("*.h5"))
    for f in files:
        evaluate(f)
