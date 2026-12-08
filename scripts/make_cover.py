#!/usr/bin/env python3
"""Image de couverture de la page : une vraie photo, les vraies cartes produites par le modèle
à chaque bloc (de plus en plus petites), puis ses vrais scores de sortie.

    python scripts/make_cover.py [modele.h5]  ->  streamlit/images/cover.png
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "edufruit_best_20250701_210941.h5"
PHOTO = ROOT / "data/raw/fruits-360/Test/Apple Red 1/321_100.jpg"
OUT = ROOT / "streamlit" / "images" / "cover.png"
CLASSES = ["Pomme", "Banane", "Avocat", "Concombre", "Citron"]
BLOCKS = ["max_pooling2d", "max_pooling2d_1", "max_pooling2d_2", "dropout_3"]

W, H = 2400, 600
INK, MUTE, LINE = (31, 41, 55), (107, 114, 128), (209, 213, 219)
GREEN, LIGHT, TRACK = (61, 107, 36), (143, 191, 116), (238, 242, 234)
DARK = np.array([31, 58, 18], dtype=np.float32)       # encre des cartes : blanc -> vert très foncé
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(weight, size):
    return ImageFont.truetype(FONT.format(weight), size)


def ink(fmap, size):
    """Carte d'activation -> vignette « imprimée » : blanc = rien, vert foncé = forte réponse."""
    v = fmap - fmap.min()
    v = v / (v.max() or 1.0)
    rgb = 255 - v[..., None] * (255 - DARK)
    return Image.fromarray(rgb.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)


def main():
    model = tf.keras.models.load_model(MODEL, compile=False)
    photo = Image.open(PHOTO).convert("RGB").resize((100, 100))
    x = np.asarray(photo, dtype=np.float32)[None] / 255.0
    probe = tf.keras.Model(model.inputs[0], [model.get_layer(n).output for n in BLOCKS])
    acts = [a[0] for a in probe(x, training=False)]
    probs = model.predict(x, verbose=0)[0]
    fruit_mask = ((np.asarray(photo).min(axis=2) < 235) * 255).astype(np.uint8)

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    cy = 270                                                     # axe horizontal du dessin
    label_y = 505

    # colonnes : (largeur de vignette, écart) pour chaque bloc ; 3 x 3 cartes par bloc
    cols = [(112, 8), (80, 7), (56, 6), (38, 5)]
    x0, gap_col = 90, 70
    photo_size = 300
    boxes = [(x0, cy - photo_size // 2, x0 + photo_size, cy + photo_size // 2)]
    img.paste(photo.resize((photo_size, photo_size), Image.Resampling.LANCZOS), boxes[0][:2])
    x = x0 + photo_size + gap_col
    for (tile, gap), a in zip(cols, acts):
        a = np.asarray(a)
        # les 9 cartes qui réagissent le plus au fruit (et pas au fond blanc)
        m = np.asarray(Image.fromarray(fruit_mask).resize(a.shape[1::-1], Image.Resampling.BILINEAR)) > 127
        norm = (a - a.min(axis=(0, 1))) / (np.ptp(a, axis=(0, 1)) + 1e-6)
        best = np.argsort(norm[m].mean(axis=0) - norm[~m].mean(axis=0))[::-1][:9]
        side = 3 * tile + 2 * gap
        top = cy - side // 2
        for k, c in enumerate(best):
            r, q = divmod(k, 3)
            px, py = x + q * (tile + gap), top + r * (tile + gap)
            img.paste(ink(a[..., c], tile), (px, py))
            d.rectangle([px, py, px + tile - 1, py + tile - 1], outline=(229, 231, 235))
        boxes.append((x, top, x + side, top + side))
        x += side + gap_col

    # sortie : les 5 scores
    out_x, row_h = x + 10, 56
    out_top = cy - (len(CLASSES) * row_h) // 2
    bar_x, bar_w = out_x + 210, 330
    win = int(np.argmax(probs))
    for i, name in enumerate(CLASSES):
        y = out_top + i * row_h + row_h // 2
        bold = i == win
        d.text((out_x, y), name, font=font("Bold" if bold else "Regular", 32), fill=INK if bold else MUTE, anchor="lm")
        d.rounded_rectangle([bar_x, y - 9, bar_x + bar_w, y + 9], radius=9, fill=TRACK)
        fill_w = max(18, int(bar_w * float(probs[i])))
        d.rounded_rectangle([bar_x, y - 9, bar_x + fill_w, y + 9], radius=9, fill=GREEN if bold else LIGHT)
        d.text((bar_x + bar_w + 18, y), f"{probs[i] * 100:.0f} %", font=ImageFont.truetype(MONO, 26),
               fill=INK if bold else MUTE, anchor="lm")
    boxes.append((out_x, out_top, out_x, out_top + len(CLASSES) * row_h))

    # fins traits qui relient chaque étape à la suivante (le « tunnel » se resserre)
    for (a0, a1), (b0, b1) in zip([(b[2], b) for b in boxes[:-1]], [(b[0], b) for b in boxes[1:]]):
        for ya, yb in ((a1[1], b1[1]), (a1[3], b1[3])):
            d.line([(a0 + 6, ya), (b0 - 6, yb)], fill=LINE, width=2)

    # légendes sous chaque étape
    names = [("La photo", "100×100 pixels")] + [
        (f"Bloc {i + 1}", f"{a.shape[-1]} cartes {a.shape[0]}×{a.shape[1]}") for i, a in enumerate(map(np.asarray, acts))
    ] + [("La décision", "5 scores")]
    for (bx0, _, bx1, _), (head, sub_) in zip(boxes, names):
        cx = (bx0 + bx1) / 2 if bx1 > bx0 else bx0 + 270
        d.text((cx, label_y), head, font=font("SemiBold", 24), fill=INK, anchor="mm")
        d.text((cx, label_y + 32), sub_, font=font("Regular", 21), fill=MUTE, anchor="mm")

    # centrer le dessin horizontalement
    from PIL import ImageChops
    x_min, _, x_max, _ = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    final = Image.new("RGB", (W, H), "white")
    final.paste(img.crop((x_min, 0, x_max, H)), ((W - (x_max - x_min)) // 2, 0))
    img = final
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print("écrit", OUT.relative_to(ROOT), img.size, "->", CLASSES[win], f"{probs[win]:.1%}")


if __name__ == "__main__":
    main()
