"""
training_viz.py - Section « Le vrai modèle derrière cette page » : données, augmentation, résultats.

Tout est construit à partir de fichiers réels : les images fruits-360 du dépôt, les réglages
de scripts/train_edufruitsV3.py (repris dans training_info.py) et les résultats mesurés par
scripts/evaluate_models.py (models/<nom>.eval.json).
"""

import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

import training_info as ti
from cnn_viz import image_to_data_url

CSS = """
<style>
.tv{font-family:"Source Sans Pro",sans-serif;color:#1f2937!important}
.tv *{box-sizing:border-box}
.tv .lead{font-size:15px;line-height:1.5;margin:2px 0 12px;color:#374151!important}
.tv .lead strong,.tv strong{color:#284718!important}
.tv .fruits{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.tv .fc{background:#fff;border:1px solid #dfe9d6;border-radius:12px;padding:10px}
.tv .fc h5{margin:0 0 6px;font-size:15px;color:#284718!important;display:flex;justify-content:space-between}
.tv .fc h5 span{font:600 12px "Source Code Pro",monospace;color:#6b7280!important}
.tv .vars{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.tv .vars figure{margin:0;text-align:center}
.tv .vars img{width:100%;aspect-ratio:1;border-radius:6px;display:block;background:#fff;border:1px solid #eef2ea}
.tv .vars figcaption{font-size:9.5px;line-height:1.1;margin-top:2px;color:#6b7280!important;overflow-wrap:anywhere}
.tv .bars{margin-top:8px;display:grid;grid-template-columns:auto 1fr auto;gap:3px 6px;align-items:center;font-size:11.5px}
.tv .bars i{display:block;height:8px;border-radius:4px}
.tv .bars em{font:600 11px "Source Code Pro",monospace;font-style:normal;color:#374151!important;text-align:right}
.tv .tot{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 4px}
.tv .stat{flex:1 1 150px;background:#fff;border:1px solid #dfe9d6;border-radius:12px;padding:10px 12px}
.tv .stat b{display:block;font:700 24px/1.1 "Source Code Pro",monospace;color:#284718!important}
.tv .stat b.warn{color:#a16207!important}
.tv .stat span{font-size:12.5px;color:#4b5563!important;line-height:1.3;display:block;margin-top:3px}
.tv .aug{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:10px}
.tv .aug figure{margin:0;background:#fff;border:1px solid #dfe9d6;border-radius:10px;padding:6px;text-align:center}
.tv .aug figure.orig{border:2px solid #284718}
.tv .aug img{width:100%;aspect-ratio:1;border-radius:6px;display:block}
.tv .aug figcaption{font-size:12px;font-weight:600;margin-top:4px;color:#284718!important;line-height:1.2}
.tv .aug figcaption small{display:block;font-weight:400;color:#6b7280!important;font-size:11px}
.tv .cm{display:grid;grid-template-columns:auto repeat(5,minmax(38px,1fr));gap:3px;max-width:520px;font-size:12px}
.tv .cm .h{font-weight:700;text-align:center;color:#284718!important;align-self:end;padding-bottom:2px}
.tv .cm .r{font-weight:700;color:#284718!important;white-space:nowrap;padding-right:6px;align-self:center}
.tv .cm .c{text-align:center;padding:8px 0;border-radius:6px;font:600 13px "Source Code Pro",monospace}
.tv .axis{font-size:11.5px;color:#6b7280!important;margin:2px 0 6px}
.tv .two{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px;align-items:start}
.tv h4{margin:16px 0 6px;font-size:16px;color:#284718!important}
.tv .pics{display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));gap:8px}
.tv .pics figure{margin:0;background:#fff;border:1px solid #dfe9d6;border-radius:10px;padding:5px;text-align:center}
.tv .pics figure.ko{border-color:#f3b4b4;background:#fff7f7}
.tv .pics img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block}
.tv .pics figcaption{font-size:11.5px;line-height:1.25;margin-top:4px;color:#374151!important}
.tv .note{background:#fff8e6;border:1px solid #f1d9a6;border-radius:10px;padding:10px 12px;font-size:13.5px;
  line-height:1.45;color:#4b3b12!important;margin-top:12px}
.tv .note strong{color:#7a4f00!important}
.tv table{border-collapse:collapse;font-size:13px;width:100%;max-width:620px}
.tv th,.tv td{border-bottom:1px solid #e5e7eb;padding:6px 8px;text-align:left;color:#1f2937!important}
.tv th{font-weight:700;color:#284718!important}
.tv td.n{font-family:"Source Code Pro",monospace;text-align:right}
.tv tr.cur td{background:#f3f7ef;font-weight:600}
@media (max-width:520px){.tv .cm{font-size:11px}.tv .cm .c{padding:6px 0;font-size:12px}
  .tv .aug{grid-template-columns:repeat(3,1fr);gap:6px}.tv .pics{grid-template-columns:repeat(3,1fr)}}
</style>
"""

FRUIT_COLORS = {"Pomme": "#dc2626", "Banane": "#eab308", "Avocat": "#3f6212",
                "Concombre": "#16a34a", "Citron": "#facc15"}


def _thumb(path, size=100):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return image_to_data_url(ImageOps.fit(img, (size, size), Image.Resampling.LANCZOS))


def _fmt(n):
    return f"{n:,}".replace(",", " ")


# ----------------------------------------------------------------------------
# 1. Les données
# ----------------------------------------------------------------------------

def dataset_counts():
    return ({f: len(ti.image_paths("Training", f)) for f in ti.CLASSES},
            {f: len(ti.image_paths("Test", f)) for f in ti.CLASSES})


def render_dataset(train, test):
    top = max(train.values()) or 1
    cards = []
    for fruit, emoji in zip(ti.CLASSES, ti.EMOJIS):
        varieties = []
        for v in ti.CLASS_MAPPING[fruit]:
            files = sorted((ti.DATASET_DIR / "Training" / v).glob("*.jpg"))
            if files:
                varieties.append(f'<figure><img src="{_thumb(files[len(files) // 3])}" alt="{v}">'
                                 f'<figcaption>{v}</figcaption></figure>')
        col = FRUIT_COLORS[fruit]
        cards.append(
            f'<div class="fc"><h5>{emoji} {fruit}<span>{len(ti.CLASS_MAPPING[fruit])} variétés</span></h5>'
            f'<div class="vars">{"".join(varieties)}</div>'
            f'<div class="bars"><span>Entraînement</span><i style="width:{100 * train[fruit] / top:.0f}%;'
            f'background:{col}"></i><em>{_fmt(train[fruit])}</em>'
            f'<span>Test</span><i style="width:{100 * test[fruit] / top:.0f}%;background:{col};opacity:.45"></i>'
            f'<em>{_fmt(test[fruit])}</em></div></div>')
    n_tr, n_te = sum(train.values()), sum(test.values())
    return CSS + (
        '<div class="tv"><p class="lead">Le réseau a appris à partir de <strong>vraies photos</strong> du jeu de '
        'données public <strong>Fruits-360</strong> : chaque fruit est photographié sous tous les angles, sur fond '
        'blanc, en 100×100 pixels. Les variétés ci-dessous ont été regroupées en <strong>5 classes</strong>.</p>'
        f'<div class="fruits">{"".join(cards)}</div>'
        '<div class="tot">'
        f'<div class="stat"><b>{_fmt(n_tr)}</b><span>images d\'<strong>entraînement</strong> : le réseau les voit '
        'et ajuste ses poids</span></div>'
        f'<div class="stat"><b>{_fmt(n_te)}</b><span>images de <strong>test</strong> : mises de côté pour mesurer '
        'la réussite</span></div>'
        f'<div class="stat"><b>{sum(len(v) for v in ti.CLASS_MAPPING.values())}</b><span>variétés de fruits '
        'regroupées en 5 classes</span></div></div>'
        '<p class="lead" style="font-size:13px;margin-top:8px">Les classes ne sont pas équilibrées : il y a presque '
        '3 fois plus d\'avocats que de concombres. Le script d\'entraînement compense avec des <strong>poids de '
        'classe</strong> (une erreur sur un concombre compte plus).</p></div>')


# ----------------------------------------------------------------------------
# 2. L'augmentation
# ----------------------------------------------------------------------------

def _shift(img, dx, dy):
    w, h = img.size
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, -dx * w, 0, 1, -dy * h),
                         resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))


def _zoom(img, z):
    w, h = img.size
    return img.transform(img.size, Image.Transform.AFFINE,
                         (1 / z, 0, w / 2 * (1 - 1 / z), 0, 1 / z, h / 2 * (1 - 1 / z)),
                         resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))


def _shear(img, s):
    w, _ = img.size
    return img.transform(img.size, Image.Transform.AFFINE, (1, s, -s * w / 2, 0, 1, 0),
                         resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))


def _color_shift(img, amount):
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + np.array([amount, -amount / 2, -amount / 2]) * 255
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _random_aug(img, rng):
    """Un tirage au hasard avec tous les réglages de l'entraînement à la fois."""
    a = ti.AUGMENTATION
    img = img.rotate(rng.uniform(-a["rotation_range"], a["rotation_range"]),
                     resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
    img = _shear(img, rng.uniform(-a["shear_range"], a["shear_range"]))
    img = _zoom(img, rng.uniform(1 - a["zoom_range"], 1 + a["zoom_range"]))
    img = _shift(img, rng.uniform(-a["width_shift_range"], a["width_shift_range"]),
                 rng.uniform(-a["height_shift_range"], a["height_shift_range"]))
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if rng.random() < 0.5:
        img = ImageOps.flip(img)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(*a["brightness_range"]))
    return _color_shift(img, rng.uniform(-a["channel_shift_range"], a["channel_shift_range"]) / 2)


def render_augmentation(path, seed=0):
    a = ti.AUGMENTATION
    img = Image.open(path).convert("RGB")
    tiles = [
        (img, "Original", "image du jeu de données", True),
        (img.rotate(a["rotation_range"], resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255)),
         "Rotation", f"jusqu'à ±{a['rotation_range']}°", False),
        (_shift(img, a["width_shift_range"] * .8, -a["height_shift_range"] * .5),
         "Décalage", f"jusqu'à {a['width_shift_range']:.0%} de l'image", False),
        (_zoom(img, 1 + a["zoom_range"]), "Zoom avant", f"×{1 + a['zoom_range']:.1f}", False),
        (_zoom(img, 1 - a["zoom_range"]), "Zoom arrière", f"×{1 - a['zoom_range']:.1f}", False),
        (_shear(img, a["shear_range"]), "Cisaillement", f"jusqu'à {a['shear_range']}", False),
        (ImageOps.mirror(img), "Miroir", "gauche ↔ droite", False),
        (ImageOps.flip(img), "Miroir", "haut ↕ bas", False),
        (ImageEnhance.Brightness(img).enhance(a["brightness_range"][0]), "Plus sombre",
         f"luminosité {a['brightness_range'][0]:.0%}", False),
        (ImageEnhance.Brightness(img).enhance(a["brightness_range"][1]), "Plus clair",
         f"luminosité {a['brightness_range'][1]:.0%}", False),
        (_color_shift(img, a["channel_shift_range"] / 2), "Couleurs", "léger décalage des canaux", False),
    ]
    rng = random.Random(seed)
    tiles += [(_random_aug(img, rng), "Tout à la fois", f"tirage n°{i + 1}", False) for i in range(5)]
    figs = "".join(
        f'<figure class="{"orig" if orig else ""}"><img src="{image_to_data_url(t)}" alt="{name}">'
        f'<figcaption>{name}<small>{sub}</small></figcaption></figure>'
        for t, name, sub, orig in tiles)
    return CSS + (
        '<div class="tv"><p class="lead">Pendant l\'entraînement, chaque image est <strong>déformée au hasard</strong> '
        'à chaque passage : tournée, décalée, zoomée, retournée, éclaircie... Le réseau ne voit donc jamais deux fois '
        'exactement la même photo. Il apprend ainsi <strong>ce qui fait une banane</strong> (forme, couleur, '
        'texture) plutôt que de mémoriser des images précises.</p>'
        f'<div class="aug">{figs}</div>'
        '<p class="lead" style="font-size:12.5px;margin-top:10px">Chaque vignette applique un seul réglage, à sa '
        'valeur maximale, avec les limites exactes du script d\'entraînement (<code>ImageDataGenerator</code>). '
        'Les 5 dernières combinent tous les réglages au hasard, comme pendant l\'entraînement.</p></div>')


# ----------------------------------------------------------------------------
# 4. Les résultats
# ----------------------------------------------------------------------------

def _cm_cell(v, row_total, diag):
    if diag:
        bg, ink = "#dcebd0", "#1f3b10"
    elif v:
        t = min(1.0, 0.35 + v / max(row_total, 1) * 6)
        bg, ink = f"rgba(220,38,38,{t:.2f})", "#fff"
    else:
        bg, ink = "#f6f7f5", "#9ca3af"
    return f'<span class="c" style="background:{bg};color:{ink}!important">{v}</span>'


def render_results(ev, all_evals, current_model):
    cls = ev["classes"]
    emo = dict(zip(ti.CLASSES, ti.EMOJIS))
    cm = ev["confusion_matrix"]
    n_test = sum(ev["test_counts"].values())
    real = ev["real_photos"]
    ok_real = sum(r["pred"] == r["true"] for r in real)
    acc = ev["test_accuracy"] * 100

    grid = ['<span></span>'] + [f'<span class="h">{emo[c]}</span>' for c in cls]
    for i, c in enumerate(cls):
        grid.append(f'<span class="r">{emo[c]} {c}</span>')
        grid += [_cm_cell(cm[i][j], sum(cm[i]), i == j) for j in range(len(cls))]

    mistakes = "".join(
        f'<figure class="ko"><img src="{_thumb(ti.REPO_ROOT / m["path"])}" alt="">'
        f'<figcaption>{emo[m["true"]]} {m["true"]}<br>vu comme <strong>{emo[m["pred"]]} {m["pred"]}</strong>'
        f'<br>{m["confidence"] * 100:.0f} %</figcaption></figure>'
        for m in ev["mistakes"][:8])
    photos = "".join(
        f'<figure class="{"" if r["pred"] == r["true"] else "ko"}"><img src="{_thumb(ti.REPO_ROOT / r["path"])}" alt="">'
        f'<figcaption>{"✅" if r["pred"] == r["true"] else "❌"} {emo[r["true"]]} {r["true"]}<br>'
        f'réponse : <strong>{r["pred"]}</strong> {r["confidence"] * 100:.0f} %</figcaption></figure>'
        for r in real)

    rows = []
    for e in all_evals:
        ok = sum(r["pred"] == r["true"] for r in e["real_photos"])
        rows.append(f'<tr class="{"cur" if e["model"] == current_model else ""}"><td>{e["model"]}</td>'
                    f'<td class="n">{e["test_accuracy"] * 100:.2f} %</td>'
                    f'<td class="n">{ok}/{len(e["real_photos"])}</td></tr>')

    return CSS + (
        '<div class="tv"><p class="lead">Ces chiffres ont été <strong>mesurés</strong> en faisant passer chaque image '
        f'de test dans le modèle actuellement chargé (<code>{ev["model"]}</code>).</p>'
        '<div class="tot">'
        f'<div class="stat"><b>{acc:.1f} %</b><span>de bonnes réponses sur {_fmt(n_test)} images de test '
        'fruits-360</span></div>'
        f'<div class="stat"><b>{len(ev["mistakes"])}</b><span>erreurs sur {_fmt(n_test)} images</span></div>'
        f'<div class="stat"><b class="warn">{ok_real}/{len(real)}</b><span>vraies photos de téléphone reconnues '
        '(hors jeu de données)</span></div></div>'
        '<div class="two"><div><h4>La matrice de confusion</h4>'
        '<div class="axis">Lignes : le vrai fruit · colonnes : la réponse du réseau. La diagonale verte = bonnes '
        'réponses ; les cases rouges = erreurs.</div>'
        f'<div class="cm">{"".join(grid)}</div></div>'
        f'<div><h4>Ses erreurs sur le jeu de test</h4><div class="pics">{mistakes or "<p>Aucune erreur.</p>"}</div>'
        '<div class="axis" style="margin-top:6px">Les plus sûres d\'elles en premier : vues sous un angle '
        'inhabituel, ces images ressemblent vraiment à un autre fruit.</div></div></div>'
        '<h4>Et sur de vraies photos de téléphone ?</h4>'
        '<div class="axis">Photos prises à la maison, sur un plan de travail : éclairage, ombres et fond différents '
        'du jeu de données.</div>'
        f'<div class="pics">{photos}</div>'
        '<div class="note"><strong>À retenir.</strong> Sur les images de test, très proches de celles '
        f'd\'entraînement (même studio, même fond blanc), le réseau réussit {acc:.1f} %. Sur de vraies photos, '
        f'il n\'en reconnaît que {ok_real} sur {len(real)} : c\'est le problème de la <strong>généralisation</strong>. '
        'Un modèle n\'est bon que sur des images qui ressemblent à celles qu\'il a apprises.<br><br>'
        '<strong>Honnêteté sur le chiffre.</strong> Pendant l\'entraînement, ces mêmes images de test ont servi de '
        '<em>validation</em> pour choisir la meilleure époque (modèle « best ») et décider de l\'arrêt. Le '
        f'{acc:.1f} % est donc un peu optimiste : un troisième jeu d\'images, jamais utilisé, serait plus juste.</div>'
        '<h4>Les modèles entraînés pour ce projet</h4>'
        '<table><tr><th>Modèle</th><th>Test fruits-360</th><th>Vraies photos</th></tr>'
        f'{"".join(rows)}</table>'
        '<div class="axis" style="margin-top:6px">Le meilleur score de test n\'est pas forcément le meilleur modèle '
        'dans la vraie vie. « best » et « final » du 01/07 ont les mêmes poids : l\'arrêt anticipé a restauré la '
        'meilleure époque.</div></div>')
