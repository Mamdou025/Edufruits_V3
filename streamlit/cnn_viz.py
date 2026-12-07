"""
cnn_viz.py - Visualisations animées des blocs du CNN EduFruit.

Les animations sont en HTML/CSS pur (rendues avec st.html) : elles s'adaptent
à la largeur de l'écran et n'ont pas besoin de JavaScript. Les cartes de
caractéristiques affichées sont les VRAIES sorties des couches du modèle
pour l'image choisie par l'utilisateur.
"""

import base64
import io
from itertools import count

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image

_COLORMAP = colormaps["viridis"]
_PALETTE = (_COLORMAP(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8).flatten().tolist()
_viz_ids = count()

# Couches du Bloc 1, dans l'ordre du modèle entraîné
BLOCK1_LAYERS = ["conv2d", "batch_normalization", "conv2d_1", "max_pooling2d"]


# ----------------------------------------------------------------------------
# Activations réelles
# ----------------------------------------------------------------------------

def get_activations(model, image_array, layer_names):
    """Retourne {nom_couche: activations (H, W, C)} pour une image (1, 100, 100, 3)."""
    cache = getattr(model, "_edufruit_probes", None)
    if cache is None:
        cache = {}
        model._edufruit_probes = cache
    key = tuple(layer_names)
    if key not in cache:
        outputs = [model.get_layer(name).output for name in layer_names]
        cache[key] = tf.keras.Model(inputs=model.inputs[0], outputs=outputs)
    results = cache[key](image_array, training=False)
    if not isinstance(results, (list, tuple)):
        results = [results]
    return {name: np.asarray(r)[0] for name, r in zip(layer_names, results)}


def feature_map_to_png(fmap, scale=None):
    """Carte 2D -> PNG base64 coloré (viridis).

    Sans `scale`, le contraste est normalisé par carte ; avec scale=(lo, hi),
    toutes les cartes partagent la même échelle (utile pour comparer).
    """
    lo, hi = scale if scale is not None else (np.percentile(fmap, 1), np.percentile(fmap, 99))
    if hi - lo < 1e-6:
        norm = np.zeros_like(fmap)
    else:
        norm = np.clip((fmap - lo) / (hi - lo), 0, 1)
    # WebP qualité 90 : ~4× plus léger qu'un PNG, sans différence visible
    img = Image.fromarray((norm * 255).astype(np.uint8), mode="L").convert("P")
    img.putpalette(_PALETTE)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=90, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _png_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def most_active_channels(act, k, max_corr=0.85):
    """k canaux riches ET différents : par variance décroissante, en écartant
    les cartes trop corrélées à celles déjà choisies."""
    flat = act.reshape(-1, act.shape[-1])
    order = np.argsort(flat.var(axis=0))[::-1]
    chosen = []
    for c in order:
        if flat[:, c].std() < 1e-6:
            break
        if all(abs(np.corrcoef(flat[:, c], flat[:, o])[0, 1]) < max_corr for o in chosen):
            chosen.append(int(c))
        if len(chosen) == k:
            return chosen
    rest = [int(c) for c in order if int(c) not in chosen]
    return chosen + rest[:k - len(chosen)]


def shared_scale(act, channels):
    vals = act[..., channels]
    return float(np.percentile(vals, 1)), float(np.percentile(vals, 99))


# ----------------------------------------------------------------------------
# Moteur d'animation : scènes + lecture auto ou pas à pas (CSS uniquement)
# ----------------------------------------------------------------------------

BASE_CSS = """
.cv{overflow:hidden;--g:#284718;--g2:#8fbf74;--ink:#1f2937;--mute:#6b7280;--line:#e5e7eb;
  --tile:clamp(78px,17vw,168px);--half:clamp(39px,8.5vw,84px);font-family:"Source Sans Pro","Source Sans",sans-serif;
  color:var(--ink)!important;background:linear-gradient(180deg,#fbfdf9,#f3f7ef);
  border:1px solid #dfe9d6;border-radius:16px;padding:14px 14px 10px;margin:6px 0 4px}
.cv input{position:absolute;opacity:0;pointer-events:none}
.cv .ctl{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.cv .ctl label{cursor:pointer;user-select:none;font-size:13px;line-height:1;padding:7px 10px;
  border-radius:999px;border:1px solid #cfdcc4;background:#fff;color:var(--g)!important;white-space:nowrap}
.cv .ctl label b{font-weight:700;margin-right:4px}
.cv .stage{display:grid}
.cv .scene{grid-area:1/1;opacity:0;visibility:hidden;display:flex;flex-direction:column;align-items:center}
.cv .row{display:flex;align-items:center;justify-content:center;gap:clamp(8px,2.5vw,28px);
  width:100%;min-height:calc(var(--tile)*1.55)}
.cv .op{display:flex;flex-direction:column;align-items:center;gap:6px;min-width:56px;text-align:center}
.cv .chip{background:var(--g);color:#fff!important;border-radius:10px;padding:6px 9px;font-size:12.5px;
  font-weight:600;line-height:1.2}
.cv .arrow{width:clamp(28px,5vw,60px);height:2px;background:var(--g2);position:relative}
.cv .arrow:after{content:"";position:absolute;right:-1px;top:-4px;border-left:8px solid var(--g2);
  border-top:5px solid transparent;border-bottom:5px solid transparent}
.cv .box{position:relative;display:flex;flex-direction:column;align-items:center;gap:6px}
.cv .dim{font:600 12px/1 "Source Code Pro",monospace;color:var(--g)!important;background:#fff;
  border:1px solid #dfe9d6;border-radius:6px;padding:4px 6px}
.cv .stack{position:relative;width:calc(var(--tile) + var(--n,0)*var(--off,7px));
  height:calc(var(--tile) + var(--n,0)*var(--off,7px))}
.cv .lay{position:absolute;width:var(--tile);height:var(--tile);border-radius:6px;
  image-rendering:pixelated;box-shadow:0 1px 3px rgba(0,0,0,.18);outline:1px solid rgba(255,255,255,.65);
  left:calc(var(--i)*var(--off,7px));top:calc((var(--n,0) - var(--i))*var(--off,7px))}
.cv .kern{position:absolute;left:calc(var(--n,0)*var(--off,7px));top:0;width:calc(var(--tile)*.2);height:calc(var(--tile)*.2);
  border:2px solid #facc15;border-radius:3px;background:
  linear-gradient(#facc1540,#facc1540),
  repeating-linear-gradient(90deg,transparent 0 31%,#facc15 31% 34%),
  repeating-linear-gradient(0deg,transparent 0 31%,#facc15 31% 34%);
  box-shadow:0 0 0 3px rgba(250,204,21,.25)}
.cv .kern.pool{border-color:#f97316;background:linear-gradient(#f9731630,#f9731630),
  linear-gradient(90deg,transparent 48%,#f97316 48% 52%,transparent 52%),
  linear-gradient(0deg,transparent 48%,#f97316 48% 52%,transparent 52%)}
.cv .x{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  font:700 calc(var(--tile)*.42)/1 sans-serif;color:#ef4444!important;opacity:0}
.cv .cap{max-width:720px;text-align:center;font-size:14.5px;line-height:1.45;color:#374151!important;
  margin:10px auto 2px;min-height:3.2em}
.cv .cap strong{color:var(--g)!important}
.cv .ttl{font-weight:700;color:var(--g)!important;font-size:15px;margin-top:4px}
@media (max-width:520px){.cv{padding:10px 8px 8px;--tile:clamp(58px,18vw,90px);--half:clamp(29px,9vw,45px)}
  .cv .chip{max-width:70px}.cv .row{gap:8px}.cv .ctl label{font-size:12px;padding:6px 8px}
  .cv .chip{font-size:11px;padding:5px 6px}.cv .cap{font-size:13.5px}}
"""


class Anim:
    """Assemble scènes et keyframes ; produit le HTML autonome d'une visualisation."""

    def __init__(self, step_seconds=4.0):
        self.id = f"cv{next(_viz_ids)}"
        self.D = step_seconds
        self.scenes = []          # (label court, html)
        self._k = count()
        self._pending = []

    def scene(self, label, html):
        self.scenes.append((label, html))
        return len(self.scenes) - 1

    def animate(self, scene_i, selector, frames, timing="ease-in-out"):
        """Anime `selector` (dans la scène) ; frames = {pourcentage local: css}.

        En lecture auto, les pourcentages sont replacés dans la fenêtre de la
        scène sur la boucle complète ; en pas à pas, l'animation boucle seule.
        """
        name = f"{self.id}k{next(self._k)}"
        self._pending.append((scene_i, selector, frames, timing, name))

    def _keyframes(self, name, frames):
        body = "".join(f"{p}%{{{css}}}" for p, css in sorted(frames.items()))
        return f"@keyframes {name}{{{body}}}"

    def _global_frames(self, i, n, frames):
        lo, span = 100 * i / n, 100 / n
        items = sorted(frames.items())
        out = {0: items[0][1], 100: items[-1][1]}
        for p, css in items:
            out[round(lo + span * p / 100, 3)] = css
        return out

    def render(self):
        n, D, T, vid = len(self.scenes), self.D, self.D * len(self.scenes), self.id
        css = [BASE_CSS]
        auto = f"#{vid}-auto:checked~.stage"
        # Visibilité des scènes
        for i in range(n):
            lo, hi = 100 * i / n, 100 * (i + 1) / n
            fade = min(2.5, 100 / n * 0.12)
            frames = {0: "opacity:0;visibility:hidden"}
            if i == 0:
                frames = {0: "opacity:1;visibility:visible"}
            else:
                frames[round(lo - 0.01, 3)] = "opacity:0;visibility:hidden"
                frames[round(lo + fade, 3)] = "opacity:1;visibility:visible"
            frames[round(hi - fade, 3)] = "opacity:1;visibility:visible"
            frames[round(hi, 3)] = "opacity:0;visibility:hidden"
            frames[100] = frames.get(100, "opacity:0;visibility:hidden")
            name = f"{vid}vis{i}"
            css.append(self._keyframes(name, frames))
            css.append(f"{auto} .s{i}{{animation:{name} {T}s linear infinite}}")
            css.append(f"#{vid}-st{i}:checked~.stage .s{i}{{opacity:1;visibility:visible}}")
            # Pastille du pas courant, synchronisée en lecture auto
            hl = "background:#dcebd0;border-color:var(--g);box-shadow:inset 0 0 0 1px var(--g)"
            off = "background:#fff;border-color:#cfdcc4;box-shadow:none"
            lname = f"{vid}lab{i}"
            lf = {0: hl if i == 0 else off, 100: off}
            if i > 0:
                lf[round(lo - 0.01, 3)] = off
            lf[round(lo, 3)] = hl
            lf[round(hi - 0.01, 3)] = hl
            lf[round(hi, 3)] = off
            css.append(self._keyframes(lname, lf))
            css.append(f"#{vid}-auto:checked~.ctl .l{i}{{animation:{lname} {T}s steps(1,end) infinite}}")
            css.append(f"#{vid}-st{i}:checked~.ctl .l{i}{{{hl}}}")
        css.append(f"#{vid}-auto:checked~.ctl .la{{background:#f3f7ef;border-color:var(--g)}}")
        # Animations internes
        for scene_i, selector, frames, timing, name in self._pending:
            css.append(self._keyframes(name + "l", frames))
            css.append(self._keyframes(name + "g", self._global_frames(scene_i, n, frames)))
            css.append(f"{auto} .s{scene_i} {selector}{{animation:{name}g {T}s {timing} infinite}}")
            css.append(f"#{vid}-st{scene_i}:checked~.stage .s{scene_i} {selector}"
                       f"{{animation:{name}l {D}s {timing} infinite}}")
        css.append(f"@media (prefers-reduced-motion:reduce){{#{vid} *{{animation:none!important}}"
                   f"#{vid} .s0{{opacity:1;visibility:visible}}}}")
        css_txt = "\n".join(css).replace(".cv", f"#{vid}")

        radios = [f'<input type="radio" name="{vid}" id="{vid}-auto" checked>']
        radios += [f'<input type="radio" name="{vid}" id="{vid}-st{i}">' for i in range(n)]
        labels = [f'<label class="la" for="{vid}-auto">▶ Lecture auto</label>']
        labels += [f'<label class="l{i}" for="{vid}-st{i}"><b>{i + 1}</b>{lab}</label>'
                   for i, (lab, _) in enumerate(self.scenes)]
        scenes = "".join(f'<div class="scene s{i}">{html}</div>'
                         for i, (_, html) in enumerate(self.scenes))
        return (f"<style>{css_txt}</style><div class=\"cv\" id=\"{vid}\">{''.join(radios)}"
                f"<div class=\"ctl\">{''.join(labels)}</div><div class=\"stage\">{scenes}</div></div>")


# ----------------------------------------------------------------------------
# Briques HTML
# ----------------------------------------------------------------------------

def _stack(srcs, cls="", extra="", off=7):
    n = len(srcs) - 1
    layers = "".join(f'<img class="lay {cls}" style="--i:{i}" src="{s}" alt="">'
                     for i, s in enumerate(srcs))
    return f'<div class="stack" style="--n:{n};--off:{off}px">{layers}{extra}</div>'


def _box(inner, dim):
    return f'<div class="box">{inner}<span class="dim">{dim}</span></div>'


def _op(text):
    return f'<div class="op"><span class="chip">{text}</span><span class="arrow"></span></div>'


def _caption(title, text):
    return f'<div class="ttl">{title}</div><div class="cap">{text}</div>'


def _scan_frames(rows=4, start=8, end=88):
    """Trajet en zigzag du filtre sur l'image (pourcentages locaux)."""
    pos = []
    for r in range(rows):
        y = f"calc(var(--tile)*{0.8 * r / (rows - 1):.3f})"
        xs = ["0px", "calc(var(--tile)*.8)"]
        if r % 2:
            xs.reverse()
        pos += [(xs[0], y), (xs[1], y)]
    frames = {0: f"transform:translate({pos[0][0]},{pos[0][1]});opacity:0"}
    for j, (x, y) in enumerate(pos):
        t = start + (end - start) * j / (len(pos) - 1)
        frames[round(t, 2)] = f"transform:translate({x},{y});opacity:1"
    x, y = pos[-1]
    frames[end + 6] = frames[100] = f"transform:translate({x},{y});opacity:0"
    return frames


def _reveal_frames(start=8, end=88):
    """Révèle la carte de sortie de haut en bas, au rythme du filtre."""
    return {0: "clip-path:inset(0 0 100% 0)", start: "clip-path:inset(0 0 100% 0)",
            end: "clip-path:inset(0 0 0 0)", 100: "clip-path:inset(0 0 0 0)"}


def _appear_frames(k, total, start=10, end=70):
    t = start + (end - start) * k / max(1, total - 1)
    return {0: "opacity:0;transform:translateY(-6px)", round(t, 2): "opacity:0;transform:translateY(-6px)",
            round(t + 6, 2): "opacity:1;transform:none", 100: "opacity:1;transform:none"}


# ----------------------------------------------------------------------------
# Bloc 1
# ----------------------------------------------------------------------------

def render_block1(image_array, acts, k=6):
    """HTML animé du Bloc 1 à partir de l'image (1,100,100,3) et de ses activations réelles."""
    img = (np.clip(image_array[0], 0, 1) * 255).astype(np.uint8)
    rgb_src = _png_b64(Image.fromarray(img))
    channels = []
    for c, tint in enumerate([(1, .25, .25), (.25, 1, .25), (.3, .45, 1)]):
        ch = img[..., c:c + 1].astype(np.float32) * np.array(tint, dtype=np.float32)
        channels.append(_png_b64(Image.fromarray(np.clip(ch, 0, 255).astype(np.uint8))))

    c1 = acts["conv2d"]
    picks = most_active_channels(c1, k)
    conv1 = [feature_map_to_png(c1[..., j]) for j in picks]
    bn_act = acts["batch_normalization"]
    raw_scale = shared_scale(c1, picks)
    conv1_shared = [feature_map_to_png(c1[..., j], raw_scale) for j in picks]
    bn_scale = shared_scale(bn_act, picks)
    bn = [feature_map_to_png(bn_act[..., j], bn_scale) for j in picks]
    c2 = acts["conv2d_1"]
    picks2 = most_active_channels(c2, k)
    conv2 = [feature_map_to_png(c2[..., j]) for j in picks2]
    pool = [feature_map_to_png(acts["max_pooling2d"][..., j]) for j in picks2]

    a = Anim(step_seconds=4.2)
    more = '<span class="dim" style="position:absolute;right:-6px;bottom:-6px">×32</span>'

    # 1. Entrée : l'image se sépare en 3 canaux R, V, B
    s = a.scene("Entrée", (
        '<div class="row">'
        + _box(f'<div class="stack" style="--n:0"><img class="lay" style="--i:0" src="{rgb_src}" alt=""></div>',
               "100×100 px")
        + _op("3 canaux")
        + _box(_stack(channels, "ch", off=14), "100×100×3")
        + "</div>"
        + _caption("L'image devient 3 grilles de nombres",
                   "Votre photo est réduite à <strong>100×100 pixels</strong>, puis séparée en "
                   "3 canaux : <strong>rouge, vert, bleu</strong>. Chaque pixel est un nombre entre 0 et 1.")))
    for i in range(3):
        a.animate(s, f".ch:nth-child({i + 1})", {
            0: "transform:translate(calc(var(--i)*-14px),calc((var(--i) - 2)*-14px));opacity:0",
            15 + i * 12: "transform:translate(calc(var(--i)*-14px),calc((var(--i) - 2)*-14px));opacity:1",
            40 + i * 12: "transform:none;opacity:1", 100: "transform:none;opacity:1"})

    # 2. Conv2D n°1 : le filtre 3×3 balaie l'image, 32 cartes apparaissent
    s = a.scene("Conv2D", (
        '<div class="row">'
        + _box(_stack(channels, off=4, extra='<div class="kern k1"></div>'), "100×100×3")
        + _op("Conv2D<br>32 filtres 3×3")
        + _box(_stack(conv1, "o1", extra=more), "98×98×32")
        + "</div>"
        + _caption("Conv2D n°1 : 32 filtres 3×3",
                   "Chaque filtre est une petite loupe <strong>3×3</strong> qui glisse sur toute l'image. "
                   "Là où il reconnaît son motif (un bord, un contraste…), la carte s'allume en "
                   "<strong>jaune</strong>. Ce sont les vraies réponses du modèle à votre image.")))
    a.animate(s, ".k1", _scan_frames(), "linear")
    for i in range(k):
        sel = f".o1:nth-child({i + 1})"
        a.animate(s, sel, _reveal_frames() if i == k - 1 else _appear_frames(i, k - 1, 10, 60),
                  "linear" if i == k - 1 else "ease-out")

    # 3. BatchNormalization : les cartes sont recalibrées
    s = a.scene("BatchNorm", (
        '<div class="row">'
        + _box(_stack(conv1_shared, "b0"), "98×98×32")
        + _op("Batch<br>Normalization")
        + _box(_stack(bn, "b1"), "98×98×32")
        + "</div>"
        + _caption("Normalisation : des valeurs à la même échelle",
                   "À gauche, les cartes n'ont pas la même échelle : certaines sont presque éteintes. "
                   "La normalisation les remet <strong>à la même échelle</strong> (moyenne ≈ 0, écart-type ≈ 1) : "
                   "la taille ne change pas, mais l'apprentissage devient <strong>plus stable</strong>.")))
    for i in range(k):
        a.animate(s, f".b1:nth-child({i + 1})", {
            0: "opacity:0;transform:translateX(-30px)", 20 + i * 6: "opacity:0;transform:translateX(-30px)",
            32 + i * 6: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # 4. Conv2D n°2 : combine les 32 cartes précédentes
    s = a.scene("Conv2D", (
        '<div class="row">'
        + _box(_stack(bn, off=5, extra='<div class="kern k2"></div>'), "98×98×32")
        + _op("Conv2D<br>32 filtres 3×3×32")
        + _box(_stack(conv2, "o2", extra=more), "96×96×32")
        + "</div>"
        + _caption("Conv2D n°2 : combiner les contours",
                   "Les nouveaux filtres regardent <strong>les 32 cartes à la fois</strong> : ils combinent "
                   "les bords simples en contours plus nets. On perd 1 pixel de chaque côté : 98 → 96.")))
    a.animate(s, ".k2", _scan_frames(), "linear")
    for i in range(k):
        sel = f".o2:nth-child({i + 1})"
        a.animate(s, sel, _reveal_frames() if i == k - 1 else _appear_frames(i, k - 1, 10, 60),
                  "linear" if i == k - 1 else "ease-out")

    # 5. MaxPooling 2×2 : les cartes rétrécissent de moitié
    s = a.scene("MaxPooling", (
        '<div class="row">'
        + _box(_stack(conv2, off=5, extra='<div class="kern pool k3"></div>'), "96×96×32")
        + _op("MaxPooling<br>2×2")
        + _box(f'<div style="width:var(--tile);height:var(--tile);display:flex;align-items:center;'
               f'justify-content:center"><div style="--tile:var(--half)">{_stack(pool, "p1", off=4)}</div></div>', "48×48×32")
        + "</div>"
        + _caption("MaxPooling : garder l'essentiel",
                   "Dans chaque carré de <strong>2×2 pixels</strong>, on ne garde que la valeur la plus forte. "
                   "Les cartes sont <strong>2 fois plus petites</strong> mais gardent les contours importants.")))
    a.animate(s, ".k3", _scan_frames(rows=3), "linear")
    a.animate(s, ".p1", {0: "transform:scale(2);opacity:0", 15: "transform:scale(2);opacity:.9",
                         65: "transform:scale(1);opacity:1", 100: "transform:scale(1);opacity:1"})

    # 6. Dropout : 25 % des neurones éteints pendant l'entraînement
    drop = [k - 1, k - 3] if k >= 3 else [k - 1]
    xs = "".join(f'<div class="x xd{j}" style="left:calc({j}*4px);top:calc(({k - 1} - {j})*4px);'
                 f'width:var(--tile);height:var(--tile)">✕</div>' for j in drop[:1])
    s = a.scene("Dropout", (
        '<div class="row">'
        + _box(f'<div style="width:var(--tile);height:var(--tile);display:flex;align-items:center;'
               f'justify-content:center"><div style="--tile:var(--half)">{_stack(pool, "d1", extra=xs, off=4)}</div></div>',
               "Entraînement")
        + '<div class="op"><span class="chip">Dropout 25 %</span>'
          '<span class="dim">entraînement ↔ prédiction</span></div>'
        + _box(f'<div style="width:var(--tile);height:var(--tile);display:flex;align-items:center;'
               f'justify-content:center"><div style="--tile:var(--half)">{_stack(pool, off=4)}</div></div>',
               "Prédiction → Bloc 2")
        + "</div>"
        + _caption("Dropout : apprendre sans tricher",
                   "Pendant l'<strong>entraînement</strong>, 25 % des valeurs sont éteintes au hasard pour que "
                   "le réseau ne dépende pas d'un seul détail. Pendant la <strong>prédiction</strong> "
                   "(ici), tout reste allumé.")))
    for j in drop:
        a.animate(s, f".d1:nth-child({j + 1})", {0: "filter:none", 25: "filter:none",
                                                 35: "filter:grayscale(1) brightness(.35)",
                                                 75: "filter:grayscale(1) brightness(.35)", 85: "filter:none",
                                                 100: "filter:none"})
        if j != drop[0]:
            continue
        a.animate(s, f".xd{j}", {0: "opacity:0", 25: "opacity:0", 35: "opacity:1", 75: "opacity:1",
                                 85: "opacity:0", 100: "opacity:0"})
    return a.render()


def render_feature_grid(act, columns_min=64):
    """Grille responsive de toutes les cartes réelles d'une couche."""
    tiles = "".join(
        f'<figure style="margin:0;text-align:center"><img src="{feature_map_to_png(act[..., c])}" '
        f'style="width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:5px;display:block" alt="">'
        f'<figcaption style="font-size:11px;color:#6b7280;margin-top:2px">#{c + 1}</figcaption></figure>'
        for c in range(act.shape[-1]))
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax({columns_min}px,1fr));'
            f'gap:8px">{tiles}</div>')
