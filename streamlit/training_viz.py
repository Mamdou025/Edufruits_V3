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
.tv .pics figcaption b.ok{color:#3d6b24!important}.tv .pics figcaption b.ko{color:#b91c1c!important}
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
    for fruit in ti.CLASSES:
        varieties = []
        for v in ti.CLASS_MAPPING[fruit]:
            files = sorted((ti.DATASET_DIR / "Training" / v).glob("*.jpg"))
            if files:
                varieties.append(f'<figure><img src="{_thumb(files[len(files) // 3])}" alt="{v}">'
                                 f'<figcaption>{v}</figcaption></figure>')
        col = FRUIT_COLORS[fruit]
        cards.append(
            f'<div class="fc"><h5>{fruit}<span>{len(ti.CLASS_MAPPING[fruit])} variétés</span></h5>'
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
    abbr = dict(zip(ti.CLASSES, ti.ABBR))
    cm = ev["confusion_matrix"]
    n_test = sum(ev["test_counts"].values())
    real = ev["real_photos"]
    ok_real = sum(r["pred"] == r["true"] for r in real)
    acc = ev["test_accuracy"] * 100

    grid = ['<span></span>'] + [f'<span class="h" title="{c}">{abbr[c]}</span>' for c in cls]
    for i, c in enumerate(cls):
        grid.append(f'<span class="r">{c}</span>')
        grid += [_cm_cell(cm[i][j], sum(cm[i]), i == j) for j in range(len(cls))]

    mistakes = "".join(
        f'<figure class="ko"><img src="{_thumb(ti.REPO_ROOT / m["path"])}" alt="">'
        f'<figcaption>{m["true"]}<br>vu comme <strong>{m["pred"]}</strong>'
        f'<br>{m["confidence"] * 100:.0f} %</figcaption></figure>'
        for m in ev["mistakes"][:8])
    photos = "".join(
        f'<figure class="{"" if r["pred"] == r["true"] else "ko"}"><img src="{_thumb(ti.REPO_ROOT / r["path"])}" alt="">'
        f'<figcaption><b class="{"ok" if r["pred"] == r["true"] else "ko"}">{"✓" if r["pred"] == r["true"] else "✕"}</b> {r["true"]}<br>'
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


# ---------------------------------------------------------------------------
# Onglet « Le parcours » : versions, choix des fruits, journal, leçons
# ---------------------------------------------------------------------------

JOURNEY_CSS = """
<style>
.tv blockquote.big{margin:4px 0 14px;padding:14px 16px;border-left:4px solid #3d6b24;background:#f3f7ef;
  border-radius:0 12px 12px 0;font-size:15.5px;line-height:1.5;color:#1f2937!important}
.tv blockquote.big b{color:#284718!important;font-size:17px}
.tv blockquote.big cite{display:block;margin-top:6px;font-size:12px;font-style:normal;color:#6b7280!important}
.tv .vers{display:grid;grid-template-columns:repeat(3,1fr);margin:4px 0 6px;border-top:1px solid #e5e7eb;
  border-bottom:1px solid #e5e7eb}
.tv .ver{padding:12px 18px 14px;font-size:13.5px;line-height:1.5}
.tv .ver+.ver{border-left:1px solid #e5e7eb}
.tv .ver:first-child{padding-left:0}.tv .ver:last-child{padding-right:0}
.tv .ver .vn{font:700 30px/1 "Source Code Pro",monospace;letter-spacing:-.02em}
.tv .ver.ko .vn,.tv .ver.ko .fig b{color:#b91c1c!important}
.tv .ver.warn .vn,.tv .ver.warn .fig b{color:#b45309!important}
.tv .ver.ok .vn,.tv .ver.ok .fig b{color:#3d6b24!important}
.tv .ver .when{font-size:12px;color:#6b7280!important;margin-left:8px}
.tv .ver h5{margin:6px 0 8px;font-size:15px;font-weight:700;color:#1f2937!important}
.tv .ver .figs{display:flex;gap:22px;margin:0 0 10px;padding:6px 0 8px;border-bottom:1px dashed #e5e7eb}
.tv .ver .fig b{display:block;font-size:19px;font-weight:700;line-height:1.2}
.tv .ver .fig span{font-size:11.5px;color:#6b7280!important}
.tv .ver p{margin:0 0 8px;color:#374151!important}
.tv .ver p i{font-style:normal;font-weight:700;color:#1f2937!important}
.tv .ver code{font-size:12px;background:#f3f4f6;padding:0 3px;border-radius:3px;color:#374151!important}
.tv .plans{display:grid;gap:8px}
.tv .plan{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;align-items:center;background:#fff;
  border:1px solid #dfe9d6;border-radius:12px;padding:8px 12px}
.tv .plan b{font-size:13px;color:#284718!important}
.tv .plan .chips{display:flex;flex-wrap:wrap;gap:5px}
.tv .plan .chips span{font-size:12.5px;padding:2px 8px;border-radius:999px;background:#f3f4f6;color:#374151!important}
.tv .plan .chips span.new{background:#e4efda;color:#284718!important;font-weight:700}
.tv .plan .chips span.gone{text-decoration:line-through;color:#9ca3af!important;background:#fafafa}
.tv .plan small{grid-column:2;font-size:12px;color:#6b7280!important}
.tv .tl{position:relative;margin:0;padding:0 0 0 18px;list-style:none}
.tv .tl:before{content:"";position:absolute;left:5px;top:6px;bottom:6px;width:2px;background:#dfe9d6}
.tv .tl li{position:relative;padding:0 0 10px;font-size:13.5px;line-height:1.4;color:#374151!important}
.tv .tl li:before{content:"";position:absolute;left:-17px;top:5px;width:10px;height:10px;border-radius:50%;
  background:#fff;border:2px solid #3d6b24}
.tv .tl li.v:before{background:#3d6b24}
.tv .tl .d{font:600 12px "Source Code Pro",monospace;color:#284718!important;margin-right:6px}
.tv .tl .h{font-size:11px;padding:1px 6px;border-radius:999px;background:#eef2ea;color:#4b5563!important;margin-right:6px}
.tv .tl .vt{font:700 11px "Source Code Pro",monospace;padding:1px 6px;border-radius:5px;background:#3d6b24;color:#fff!important;margin-right:6px}
.tv .lessons{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px}
.tv .lesson{background:#fff;border:1px solid #dfe9d6;border-radius:12px;padding:10px 12px}
.tv .lesson h5{margin:0 0 4px;font-size:14.5px;color:#284718!important}
.tv .lesson p{margin:0;font-size:13px;line-height:1.45;color:#374151!important}
.tv ul.redo{margin:0;padding-left:20px}
.tv ul.redo li{font-size:13.5px;line-height:1.45;margin-bottom:4px;color:#374151!important}
@media (max-width:760px){.tv .vers{grid-template-columns:1fr}.tv .ver,.tv .ver:first-child,.tv .ver:last-child{padding:12px 0}
  .tv .ver+.ver{border-left:0;border-top:1px solid #e5e7eb}
  .tv .plan{grid-template-columns:1fr}.tv .plan small{grid-column:1}}
</style>
"""

_MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
         "novembre", "décembre"]
_VERSION_DATES = {"2025-05-10": "V1", "2025-06-05": "V2", "2025-06-08": "V3"}


def _date_fr(iso):
    y, m, d = (int(x) for x in iso.split("-"))
    return f"{d}{'er' if d == 1 else ''} {_MOIS[m - 1]} {y}"


def render_journey(ev=None):
    """Le parcours du projet ; ev = résultats mesurés du modèle chargé (pour la carte V3)."""
    out = [CSS, JOURNEY_CSS, '<div class="tv">']
    out.append('<p class="lead">Le modèle de cette page n\'est pas le premier : c\'est la <strong>troisième '
               'version</strong>, après des semaines d\'essais et d\'erreurs. Voici comment on en est arrivé '
               'là, et ce que le projet a appris à son auteur.</p>')
    out.append(f'<blockquote class="big"><b>« Un modèle performant n\'est pas forcément un bon modèle. »</b>'
               f'<br>{ti.MAIN_LESSON}<cite>Extrait du rapport de projet</cite></blockquote>')

    # Les trois versions : le score affiché à l'époque face au résultat sur de vraies photos
    out.append('<h4>Trois versions du modèle</h4><div class="vers">')
    for v in ti.VERSIONS:
        score, real = v["score"], v["real"]
        if score is None and ev:
            ok = sum(p["true"] == p["pred"] for p in ev["real_photos"])
            score = f'{ev["test_accuracy"] * 100:.1f} %'.replace(".", ",")
            real = f'{ok}/{len(ev["real_photos"])} photos'
        figs = (f'<div class="figs"><div class="fig"><b>{score}</b><span>score affiché</span></div>'
                f'<div class="fig"><b>{real}</b><span>sur de vraies photos</span></div></div>') if score else ""
        nxt = f'<p><i>Ensuite :</i> {v["next"][0].lower()}{v["next"][1:]}</p>' if v["next"] else ""
        out.append(f'<div class="ver {v["tone"]}"><span class="vn">{v["tag"]}</span><span class="when">{v["date"]}</span>'
                   f'<h5>{v["title"]}</h5>{figs}<p>{v["what"]}</p>'
                   f'<p><i>Le problème :</i> {v["problem"]}</p>{nxt}</div>')
    out.append('</div>')

    # Le choix des fruits
    out.append('<h4>Les fruits ont changé deux fois</h4><div class="plans">')
    prev = None
    for name, fruits, why in ti.FRUIT_PLANS:
        chips = []
        if prev:
            chips += [f'<span class="gone">{f}</span>' for f in prev if f not in fruits]
        chips += [f'<span class="{"new" if prev and f not in prev else ""}">{f}</span>' for f in fruits]
        out.append(f'<div class="plan"><b>{name}</b><div class="chips">{"".join(chips)}</div>'
                   f'<small>{why}</small></div>')
        prev = fruits
    out.append('</div>')

    # Le journal
    first, last = ti.JOURNAL[0][0], ti.JOURNAL[-1][0]
    out.append(f'<h4>Le journal du projet</h4><p class="axis">Du {_date_fr(first)} au {_date_fr(last)} · '
               f'plus de {ti.JOURNAL_HOURS} heures de travail</p><ul class="tl">')
    for date, hours, text in ti.JOURNAL:
        tag = _VERSION_DATES.get(date)
        out.append(f'<li class="{"v" if tag else ""}"><span class="d">{_date_fr(date)}</span>'
                   f'<span class="h">{hours}</span>{f"<span class=vt>{tag}</span>" if tag else ""}{text}</li>')
    out.append('</ul>')

    # Les leçons
    out.append('<h4>Ce que j\'ai appris</h4><div class="lessons">')
    for title, text in ti.LESSONS:
        out.append(f'<div class="lesson"><h5>{title}</h5><p>{text}</p></div>')
    out.append('</div>')

    out.append('<h4>Si c\'était à refaire</h4><ul class="redo">')
    out += [f'<li>{t}</li>' for t in ti.REDO]
    out.append('</ul></div>')
    return "".join(out)


# ---------------------------------------------------------------------------
# Onglet « Les courbes » : l'historique réel d'un entraînement (models/<nom>.history.json)
# ---------------------------------------------------------------------------

CURVE_COLORS = {"train": "#3d6b24", "val": "#2563eb"}   # validés daltonisme (dataviz validate_palette)

CURVES_CSS = """
<style>
.tv .legend{display:flex;gap:18px;font-size:13px;margin:4px 0 8px;color:#374151!important}
.tv .legend span{display:inline-flex;align-items:center;gap:6px}
.tv .legend i{display:inline-block;width:18px;height:2px;border-radius:1px}
.tv .legend i.best{height:12px;width:0;border-left:1px dashed #6b7280}
.tv .charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:22px}
.tv .chart h5{margin:0 0 6px;font-size:14px;color:#1f2937!important}
.tv .plot{position:relative;height:210px;margin:24px 84px 22px 44px}
.tv .plot img{position:absolute;inset:0;width:100%;height:100%}
.tv .plot .yl,.tv .plot .xl{position:absolute;font:11px "Source Code Pro",monospace;color:#6b7280!important;white-space:nowrap}
.tv .plot .yl{right:100%;margin-right:6px;transform:translateY(-50%)}
.tv .plot .xl{top:100%;margin-top:4px;transform:translateX(-50%)}
.tv .plot .end{position:absolute;left:100%;margin-left:5px;transform:translateY(-50%);font-size:11px;font-weight:700;
  color:#374151!important;white-space:nowrap}
.tv .plot .hit{position:absolute;top:0;bottom:0;cursor:crosshair}
.tv .plot .hit:hover{background:rgba(31,41,55,.06)}
.tv .plot .bl{position:absolute;top:-17px;transform:translateX(-50%);font-size:10.5px;color:#4b5563!important;
  background:#fff;padding:0 3px;white-space:nowrap}
.tv .plot .lr{position:absolute;bottom:2px;transform:translateX(-50%);font:600 10px/1 "Source Code Pro",monospace;
  color:#6b7280!important}
.tv .facts{margin:2px 0 10px;font-size:14px;line-height:1.6;color:#374151!important}
.tv .facts b{color:#1f2937!important}
.tv details{margin-top:10px;font-size:13px}
.tv details summary{cursor:pointer;color:#284718!important;font-weight:600}
.tv details table{margin-top:6px;max-width:none}
</style>
"""


def _pct(v, d=1):
    return f"{v * 100:.{d}f} %".replace(".", ",")


def _line_chart(title, series, epochs, lo, hi, ticks, fmt, best, lr_drops):
    """Petit graphique en lignes : SVG en data-URI (st.html retire le <svg> en ligne) + étiquettes HTML."""
    n = len(epochs)
    W, H = 100.0, 100.0
    x = (lambda i: W * i / (n - 1)) if n > 1 else (lambda i: W / 2)
    y = lambda v: H * (1 - (min(max(v, lo), hi) - lo) / (hi - lo))   # noqa: E731
    grid = "".join(f"<line x1='0' x2='{W}' y1='{y(t):.2f}' y2='{y(t):.2f}' stroke='#e5e7eb' stroke-width='1' "
                   f"vector-effect='non-scaling-stroke'/>" for t in ticks)
    bx = x(best)
    lines = grid + (f"<line x1='{bx:.2f}' x2='{bx:.2f}' y1='0' y2='{H}' stroke='#6b7280' stroke-width='1' "
                    f"stroke-dasharray='3 3' vector-effect='non-scaling-stroke'/>")
    for _, color, vals in series:
        pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(vals))
        lines += (f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2' stroke-linejoin='round' "
                  f"stroke-linecap='round' vector-effect='non-scaling-stroke'/>")
    from cnn_viz import _svg_src
    html = [f'<div class="chart"><h5>{title}</h5><div class="plot"><img src="{_svg_src(lines, W, H)}" alt="">']
    html += [f'<span class="yl" style="top:{y(t):.1f}%">{fmt(t)}</span>' for t in ticks]
    step = max(1, round(n / 6 / 5) * 5) if n > 12 else max(1, n // 6)
    html += [f'<span class="xl" style="left:{x(i):.1f}%">{epochs[i]}</span>' for i in range(0, n, step)]
    html.append(f'<span class="bl" style="left:{bx:.1f}%">meilleure</span>')
    html += [f'<span class="lr" style="left:{x(i):.1f}%" title="Taux d\'apprentissage divisé par 2">÷2</span>'
             for i in lr_drops]
    # étiquettes directes en bout de ligne, écartées si elles se chevauchent
    ends = sorted(((y(vals[-1]), name) for name, _, vals in series))
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 9:
        mid = (ends[0][0] + ends[1][0]) / 2
        ends = [(mid - 4.5, ends[0][1]), (mid + 4.5, ends[1][1])]
    html += [f'<span class="end" style="top:{t:.1f}%">{name}</span>' for t, name in ends]
    # survol : une bande par époque, avec les valeurs
    w = W / n
    for i in range(n):
        vals = " · ".join(f"{name} {fmt(v[i])}" for name, _, v in series)
        html.append(f'<span class="hit" style="left:{max(0, x(i) - w / 2):.2f}%;width:{w:.2f}%" '
                    f'title="Époque {epochs[i]} : {vals}"></span>')
    html.append('</div></div>')
    return "".join(html)


def render_curves(hist):
    """Les courbes d'apprentissage enregistrées pendant l'entraînement."""
    ep = hist["epochs"]
    epochs = [e["epoch"] for e in ep]
    acc, vacc = [e["accuracy"] for e in ep], [e["val_accuracy"] for e in ep]
    loss, vloss = [e["loss"] for e in ep], [e["val_loss"] for e in ep]
    lr = [e.get("learning_rate", 0) for e in ep]
    best = max(range(len(ep)), key=lambda i: (vacc[i], -i))
    lr_drops = [i for i in range(1, len(ep)) if lr[i] < lr[i - 1] * 0.99]
    stopped = len(ep) < hist.get("max_epochs", len(ep))

    out = [CSS, CURVES_CSS, '<div class="tv">']
    out.append('<p class="lead">Pendant l\'entraînement, le réseau voit toutes les images d\'entraînement une fois par '
               '<strong>époque</strong>, puis on mesure ses progrès sur des images qu\'il n\'apprend pas '
               '(la <strong>validation</strong>). Voici les vraies courbes, enregistrées époque par époque.</p>')
    facts = [f'<b>{len(ep)}</b> époques' + (f' (arrêt anticipé, maximum {hist["max_epochs"]})' if stopped else ""),
             f'meilleure époque : <b>{epochs[best]}</b>, avec <b>{_pct(vacc[best])}</b> en validation',
             f'{hist.get("train_samples", "?")} images d\'entraînement, {hist.get("validation_samples", "?")} '
             f'de validation, par lots de {hist.get("batch_size", 32)}']
    if lr_drops:
        n = len(lr_drops)
        facts.append(f'taux d\'apprentissage divisé par 2 {"une fois" if n == 1 else f"{n} fois"} (÷2 sur les graphiques)')
    out.append('<p class="facts">' + " · ".join(facts) + '</p>')
    out.append(f'<div class="legend"><span><i style="background:{CURVE_COLORS["train"]}"></i>entraînement '
               f'(images déformées)</span><span><i style="background:{CURVE_COLORS["val"]}"></i>validation '
               f'(images intactes)</span><span><i class="best"></i>meilleure époque, celle gardée</span></div>')
    hi_loss = max(max(loss), max(vloss))
    step = 0.5 if hi_loss <= 3 else 1.0
    top = step * (int(hi_loss / step) + 1)
    out.append('<div class="charts">')
    out.append(_line_chart("Bonnes réponses (plus haut = mieux)",
                           [("entraînement", CURVE_COLORS["train"], acc), ("validation", CURVE_COLORS["val"], vacc)],
                           epochs, 0.0, 1.0, [0, .25, .5, .75, 1], lambda v: f"{v * 100:.0f} %", best, lr_drops))
    out.append(_line_chart("Erreur, ou « perte » (plus bas = mieux)",
                           [("entraînement", CURVE_COLORS["train"], loss), ("validation", CURVE_COLORS["val"], vloss)],
                           epochs, 0.0, top, [round(t * step, 2) for t in range(int(top / step) + 1)],
                           lambda v: f"{v:.1f}".replace(".", ","), best, lr_drops))
    out.append('</div>')
    rows = "".join(f'<tr{" class=cur" if i == best else ""}><td class=n>{epochs[i]}</td><td class=n>{_pct(acc[i])}</td>'
                   f'<td class=n>{_pct(vacc[i])}</td><td class=n>{loss[i]:.3f}</td><td class=n>{vloss[i]:.3f}</td>'
                   f'<td class=n>{lr[i]:.0e}</td></tr>' for i in range(len(ep)))
    out.append('<details><summary>Voir toutes les valeurs</summary><table><tr><th>Époque</th><th>Entraînement</th>'
               '<th>Validation</th><th>Perte entr.</th><th>Perte valid.</th><th>Taux d\'appr.</th></tr>'
               f'{rows}</table></details>')
    out.append('</div>')
    return "".join(out)
