#!/usr/bin/env python3
"""Images de couverture, construites avec le vrai modèle : une vraie photo de pomme, les vraies cartes
produites à chaque bloc (de plus en plus petites), puis ses vrais scores de sortie.

    python scripts/make_cover.py [modele.h5]
      -> streamlit/images/cover.png         bandeau 2400 x 600 (haut de la page, README)
      -> streamlit/images/cover_square.png  carré 1600 x 1600 (réseaux sociaux, présentation)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageChops, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "edufruit_best_20250701_210941.h5"
TEST = ROOT / "data/raw/fruits-360/Test"
PHOTO = TEST / "Apple Red 1/321_100.jpg"
FRUITS = [("Pomme", "Apple Red 1/321_100.jpg"), ("Banane", "Banana 1/100_100.jpg"),
          ("Avocat", "Avocado ripe 1/100_100.jpg"), ("Concombre", "Cucumber 3/r0_103_100.jpg"),
          ("Citron", "Lemon 1/321_100.jpg")]
CLASSES = [f for f, _ in FRUITS]
BLOCKS = ["max_pooling2d", "max_pooling2d_1", "max_pooling2d_2", "dropout_3"]
OUT_DIR = ROOT / "streamlit" / "images"

INK, MUTE, LINE = (31, 41, 55), (107, 114, 128), (214, 218, 224)
TRACK, LOSER = (241, 242, 244), (203, 207, 214)
# une couleur par bloc (validées daltonisme avec la palette dataviz) + le rouge de la pomme pour la décision
BLOCK_COLORS = ["#2563eb", "#0d9488", "#c026d3", "#d97706"]
WIN = (220, 38, 38)
FONT = "/usr/share/fonts/opentype/inter/Inter-{}.otf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(weight, size):
    return ImageFont.truetype(FONT.format(weight), size)


def rgb(hex_):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def ink(fmap, color, size):
    """Carte d'activation -> vignette « imprimée » : blanc = rien, couleur foncée = forte réponse."""
    v = fmap - fmap.min()
    v = v / (v.max() or 1.0)
    dark = np.array(rgb(color), dtype=np.float32) * 0.7
    out = 255 - v[..., None] * (255 - dark)
    return Image.fromarray(out.astype(np.uint8)).resize((size, size), Image.Resampling.NEAREST)


def run_model():
    model = tf.keras.models.load_model(MODEL, compile=False)
    photo = Image.open(PHOTO).convert("RGB").resize((100, 100))
    x = np.asarray(photo, dtype=np.float32)[None] / 255.0
    probe = tf.keras.Model(model.inputs[0], [model.get_layer(n).output for n in BLOCKS])
    acts = [np.asarray(a[0]) for a in probe(x, training=False)]
    probs = model.predict(x, verbose=0)[0]
    # les 9 cartes de chaque bloc qui réagissent le plus au fruit (et pas au fond blanc)
    mask = Image.fromarray(((np.asarray(photo).min(axis=2) < 235) * 255).astype(np.uint8))
    chosen = []
    for a in acts:
        m = np.asarray(mask.resize(a.shape[1::-1], Image.Resampling.BILINEAR)) > 127
        norm = (a - a.min(axis=(0, 1))) / (np.ptp(a, axis=(0, 1)) + 1e-6)
        chosen.append(np.argsort(norm[m].mean(axis=0) - norm[~m].mean(axis=0))[::-1][:9])
    return model, photo, acts, chosen, probs


def draw_grid(img, d, a, channels, color, x, top, tile, gap):
    for k, c in enumerate(channels):
        r, q = divmod(k, 3)
        px, py = x + q * (tile + gap), top + r * (tile + gap)
        img.paste(ink(a[..., c], color, tile), (px, py))
        d.rectangle([px, py, px + tile - 1, py + tile - 1], outline=(229, 231, 235))
    return 3 * tile + 2 * gap


def draw_scores(d, probs, x, top, row_h, name_size, bar_w, name_w):
    win = int(np.argmax(probs))
    for i, name in enumerate(CLASSES):
        y = top + i * row_h + row_h // 2
        bold = i == win
        d.text((x, y), name, font=font("Bold" if bold else "Regular", name_size), fill=INK if bold else MUTE,
               anchor="lm")
        bx = x + name_w
        d.rounded_rectangle([bx, y - 9, bx + bar_w, y + 9], radius=9, fill=TRACK)
        d.rounded_rectangle([bx, y - 9, bx + max(18, int(bar_w * float(probs[i]))), y + 9], radius=9,
                            fill=WIN if bold else LOSER)
        d.text((bx + bar_w + 16, y), f"{probs[i] * 100:.0f} %", font=ImageFont.truetype(MONO, int(name_size * .8)),
               fill=INK if bold else MUTE, anchor="lm")
    return win


def connect(d, a, b):
    """Deux fins traits entre le bord droit de la boîte a et le bord gauche de la boîte b."""
    for ya, yb in ((a[1], b[1]), (a[3], b[3])):
        d.line([(a[2] + 6, ya), (b[0] - 6, yb)], fill=LINE, width=2)


def label(d, cx, y, head, sub, color=None, size=24):
    d.text((cx, y), head, font=font("SemiBold", size), fill=INK, anchor="mm")
    if color:
        w = d.textlength(head, font=font("SemiBold", size))
        d.ellipse([cx - w / 2 - 22, y - 7, cx - w / 2 - 8, y + 7], fill=color)
    d.text((cx, y + int(size * 1.3)), sub, font=font("Regular", int(size * .88)), fill=MUTE, anchor="mm")


def block_label(i, a):
    return f"Bloc {i + 1}", f"{a.shape[-1]} cartes {a.shape[0]}×{a.shape[1]}"


def wide(photo, acts, chosen, probs):
    W, H, cy, label_y = 2400, 600, 270, 505
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    size, x = 300, 90
    boxes = [(x, cy - size // 2, x + size, cy + size // 2)]
    img.paste(photo.resize((size, size), Image.Resampling.LANCZOS), boxes[0][:2])
    x += size + 70
    for (tile, gap), a, ch, color in zip([(112, 8), (80, 7), (56, 6), (38, 5)], acts, chosen, BLOCK_COLORS):
        side = 3 * tile + 2 * gap
        draw_grid(img, d, a, ch, color, x, cy - side // 2, tile, gap)
        boxes.append((x, cy - side // 2, x + side, cy + side // 2))
        x += side + 70
    top = cy - 5 * 56 // 2
    draw_scores(d, probs, x + 10, top, 56, 32, 330, 210)
    boxes.append((x + 10, top, x + 10, top + 5 * 56))
    for a, b in zip(boxes, boxes[1:]):
        connect(d, a, b)
    label(d, (boxes[0][0] + boxes[0][2]) / 2, label_y, "La photo", "100×100 pixels")
    for i, (a, box) in enumerate(zip(acts, boxes[1:-1])):
        label(d, (box[0] + box[2]) / 2, label_y, *block_label(i, a), color=BLOCK_COLORS[i])
    label(d, boxes[-1][0] + 270, label_y, "La décision", "5 scores")
    # centrer le dessin horizontalement
    x0, _, x1, _ = ImageChops.difference(img, Image.new("RGB", img.size, "white")).getbbox()
    out = Image.new("RGB", (W, H), "white")
    out.paste(img.crop((x0, 0, x1, H)), ((W - (x1 - x0)) // 2, 0))
    return out


def square(model, photo, acts, chosen, probs):
    S, M = 1600, 110
    img = Image.new("RGB", (S, S), "white")
    d = ImageDraw.Draw(img)

    # titre
    d.text((M, 120), "EduFruit", font=font("Bold", 92), fill=INK, anchor="ls")
    d.text((M, 182), "Comment un réseau de neurones reconnaît un fruit", font=font("Regular", 40), fill=MUTE,
           anchor="ls")

    # les 5 fruits connus du modèle (vraies images du jeu de données)
    d.text((M, 270), "Les 5 fruits qu'il connaît", font=font("SemiBold", 28), fill=INK, anchor="ls")
    t, gap = 190, (S - 2 * M - 5 * 190) // 4
    for i, (name, rel) in enumerate(FRUITS):
        px = M + i * (t + gap)
        img.paste(Image.open(TEST / rel).convert("RGB").resize((t, t), Image.Resampling.LANCZOS), (px, 295))
        d.text((px + t / 2, 515), name, font=font("Medium", 28), fill=INK, anchor="mm")
    d.line([(M, 590), (S - M, 590)], fill=LINE, width=2)

    # le parcours d'une pomme : une grille de 3 x 2 cases, dans l'ordre de lecture
    d.text((M, 660), "Ce qu'il voit dans une pomme, étape par étape", font=font("SemiBold", 28), fill=INK,
           anchor="ls")
    cw = (S - 2 * M) / 3
    rows = [(840, 1000), (1195, 1330)]                         # (axe des images, ligne des légendes)
    cells = [(M + cw * (k % 3) + cw / 2, *rows[k // 3]) for k in range(6)]
    boxes = []
    cx, cy, ly = cells[0]
    size = 240
    p_box = (int(cx - size / 2), int(cy - size / 2), int(cx + size / 2), int(cy + size / 2))
    img.paste(photo.resize((size, size), Image.Resampling.LANCZOS), p_box[:2])
    boxes.append(p_box)
    label(d, cx, ly, "1 · La photo", "100×100 pixels")
    for i, (tile, g) in enumerate([(78, 7), (60, 6), (48, 5), (38, 4)]):
        cx, cy, ly = cells[i + 1]
        side = 3 * tile + 2 * g
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        draw_grid(img, d, acts[i], chosen[i], BLOCK_COLORS[i], x0, y0, tile, g)
        boxes.append((x0, y0, x0 + side, y0 + side))
        head, sub = block_label(i, acts[i])
        label(d, cx, ly, f"{i + 2} · {head}", sub, color=BLOCK_COLORS[i])
    cx, cy, ly = cells[5]
    left = int(cx - cw / 2 + 20)
    draw_scores(d, probs, left, cy - 5 * 40 // 2, 40, 24, 150, 160)
    label(d, cx, ly, "6 · La décision", "5 scores")
    for a_, b_ in ((boxes[0], boxes[1]), (boxes[1], boxes[2]), (boxes[3], boxes[4])):
        connect(d, a_, b_)
    # trois chiffres réels
    d.line([(M, 1420), (S - M, 1420)], fill=LINE, width=2)
    ev_path = MODEL.with_name(MODEL.stem + ".eval.json")
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else None
    facts = [(f"{model.count_params():,}".replace(",", " "), "paramètres appris")]
    if ev:
        facts += [(f"{sum(ev['train_counts'].values()):,}".replace(",", " "), "images d'entraînement"),
                  (f"{ev['test_accuracy'] * 100:.1f} %".replace(".", ","), "de réussite sur le test")]
    col = (S - 2 * M) / len(facts)
    for i, (big, small) in enumerate(facts):
        cx = M + col * i
        d.text((cx, 1505), big, font=font("Bold", 58), fill=INK, anchor="ls")
        d.text((cx, 1548), small, font=font("Regular", 28), fill=MUTE, anchor="ls")
    return img


def main():
    model, photo, acts, chosen, probs = run_model()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wide(photo, acts, chosen, probs).save(OUT_DIR / "cover.png", optimize=True)
    square(model, photo, acts, chosen, probs).save(OUT_DIR / "cover_square.png", optimize=True)
    win = int(np.argmax(probs))
    print("écrit cover.png et cover_square.png ->", CLASSES[win], f"{probs[win]:.1%}")


if __name__ == "__main__":
    main()
