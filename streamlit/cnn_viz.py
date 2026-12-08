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


def image_to_data_url(img):
    """Image PIL -> data URL WebP (vignettes légères)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="WEBP", quality=88, method=6)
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
.cv .stage{display:grid;grid-template-columns:minmax(0,1fr)}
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
.cv .rf{position:absolute;left:50%;top:50%;translate:-50% -50%;border:2px solid #facc15;border-radius:3px;
  background:rgba(250,204,21,.18);box-shadow:0 0 0 2000px rgba(0,0,0,.28)}
.cv .x{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  font:700 calc(var(--tile)*.42)/1 sans-serif;color:#ef4444!important;opacity:0}
.cv .cap{max-width:720px;text-align:center;font-size:14.5px;line-height:1.45;color:#374151!important;
  margin:10px auto 2px;min-height:3.2em}
.cv .cap strong{color:var(--g)!important}
.cv .ttl{font-weight:700;color:var(--g)!important;font-size:15px;margin-top:4px}
@media (max-width:360px){.cv{--tile:48px!important;--half:24px!important}.cv .chip{max-width:58px;font-size:10px!important}
  .cv .arrow{width:22px}.cv .row{gap:5px!important}.cv .op{min-width:44px}.cv .dim{font-size:10px}}
@media (max-width:520px){.cv{padding:10px 8px 8px;--tile:clamp(58px,18vw,90px);--half:clamp(29px,9vw,45px)}
  .cv .chip{max-width:80px}.cv .row{gap:8px}.cv .ctl label{font-size:12px;padding:6px 8px}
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
        self.shared = ""          # HTML fixe au-dessus des scènes (ex. schéma complet)
        self._shared_anims = []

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

    def animate_shared(self, selector, rest, per_scene, timing="ease-in-out"):
        """Anime un élément de `self.shared` selon la scène affichée.

        rest : css hors des scènes listées ; per_scene : {scène: {pourcentage local: css}}.
        """
        self._shared_anims.append((selector, rest, per_scene, timing, f"{self.id}sh{next(self._k)}"))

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
        for selector, rest, per_scene, timing, name in self._shared_anims:
            g = {}
            for i in range(n):
                lo, span = 100 * i / n, 100 / n
                if i in per_scene:
                    for p, c in sorted(per_scene[i].items()):
                        g[round(lo + 0.02 + (span - 0.04) * p / 100, 3)] = c
                else:
                    g[round(lo + 0.02, 3)] = rest
                    g[round(lo + span - 0.02, 3)] = rest
            first, last = min(g), max(g)
            g[0], g[100] = g[first], g[last]
            css.append(self._keyframes(name + "g", g))
            css.append(f"#{vid}-auto:checked~.shared {selector}{{animation:{name}g {T}s {timing} infinite}}")
            for i in range(n):
                sel = f"#{vid}-st{i}:checked~.shared {selector}"
                if i in per_scene:
                    css.append(self._keyframes(f"{name}l{i}", per_scene[i]))
                    css.append(f"{sel}{{animation:{name}l{i} {D}s {timing} infinite}}")
                else:
                    css.append(f"{sel}{{{rest}}}")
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
                f"<div class=\"ctl\">{''.join(labels)}</div>"
                + (f'<div class="shared">{self.shared}</div>' if self.shared else "")
                + f"<div class=\"stage\">{scenes}</div></div>")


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

def _half(stack_html):
    """Affiche une pile à demi-taille, centrée dans une case de taille normale."""
    return (f'<div style="width:var(--tile);height:var(--tile);display:flex;align-items:center;'
            f'justify-content:center"><div style="--tile:var(--half)">{stack_html}</div></div>')


def _input_maps(act, k):
    """Cartes d'entrée d'un bloc (= sortie du bloc précédent), même échelle de couleur."""
    picks = most_active_channels(act, k)
    return [feature_map_to_png(act[..., j]) for j in picks]


def _conv_block(a, spec, acts, in_maps, k):
    """Scènes communes d'un bloc « double convolution » :
    Conv2D -> BatchNorm -> Conv2D -> MaxPooling -> Dropout, avec les vraies cartes."""
    L = spec["layers"]
    n, n_in = spec["filters"], spec["in_channels"]
    d_in, d_c1, d_c2, d_pool = spec["dims"]
    tag = spec["tag"]
    more = f'<span class="dim" style="position:absolute;right:-6px;bottom:-6px">×{n}</span>'

    c1 = acts[L["conv1"]]
    picks = most_active_channels(c1, k)
    conv1 = [feature_map_to_png(c1[..., j]) for j in picks]
    conv1_shared = [feature_map_to_png(c1[..., j], shared_scale(c1, picks)) for j in picks]
    bn_act = acts[L["bn"]]
    bn = [feature_map_to_png(bn_act[..., j], shared_scale(bn_act, picks)) for j in picks]
    c2 = acts[L["conv2"]]
    picks2 = most_active_channels(c2, k)
    conv2 = [feature_map_to_png(c2[..., j]) for j in picks2]
    pool = [feature_map_to_png(acts[L["pool"]][..., j]) for j in picks2]
    txt = spec["text"]

    # Conv2D n°1
    s = a.scene("Conv2D", (
        '<div class="row">'
        + _box(_stack(in_maps, off=4, extra=f'<div class="kern {tag}k1"></div>'), f"{d_in}×{n_in}")
        + _op(f"Conv2D<br>{n} filtres 3×3")
        + _box(_stack(conv1, f"{tag}o1", extra=more), f"{d_c1}×{n}")
        + "</div>" + _caption(*txt["conv1"])))
    a.animate(s, f".{tag}k1", _scan_frames(), "linear")
    for i in range(k):
        a.animate(s, f".{tag}o1:nth-child({i + 1})",
                  _reveal_frames() if i == k - 1 else _appear_frames(i, k - 1, 10, 60),
                  "linear" if i == k - 1 else "ease-out")

    # BatchNormalization
    s = a.scene("BatchNorm", (
        '<div class="row">'
        + _box(_stack(conv1_shared), f"{d_c1}×{n}")
        + _op("Batch<br>Normalization")
        + _box(_stack(bn, f"{tag}b1"), f"{d_c1}×{n}")
        + "</div>" + _caption(*txt["bn"])))
    for i in range(k):
        a.animate(s, f".{tag}b1:nth-child({i + 1})", {
            0: "opacity:0;transform:translateX(-30px)", 20 + i * 6: "opacity:0;transform:translateX(-30px)",
            32 + i * 6: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # Conv2D n°2
    s = a.scene("Conv2D", (
        '<div class="row">'
        + _box(_stack(bn, off=5, extra=f'<div class="kern {tag}k2"></div>'), f"{d_c1}×{n}")
        + _op(f"Conv2D<br>{n} filtres 3×3×{n}")
        + _box(_stack(conv2, f"{tag}o2", extra=more), f"{d_c2}×{n}")
        + "</div>" + _caption(*txt["conv2"])))
    a.animate(s, f".{tag}k2", _scan_frames(), "linear")
    for i in range(k):
        a.animate(s, f".{tag}o2:nth-child({i + 1})",
                  _reveal_frames() if i == k - 1 else _appear_frames(i, k - 1, 10, 60),
                  "linear" if i == k - 1 else "ease-out")

    # MaxPooling 2×2
    s = a.scene("MaxPooling", (
        '<div class="row">'
        + _box(_stack(conv2, off=5, extra=f'<div class="kern pool {tag}k3"></div>'), f"{d_c2}×{n}")
        + _op("MaxPooling<br>2×2")
        + _box(_half(_stack(pool, f"{tag}p1", off=4)), f"{d_pool}×{n}")
        + "</div>" + _caption(*txt["pool"])))
    a.animate(s, f".{tag}k3", _scan_frames(rows=3), "linear")
    a.animate(s, f".{tag}p1", {0: "transform:scale(2);opacity:0", 15: "transform:scale(2);opacity:.9",
                               65: "transform:scale(1);opacity:1", 100: "transform:scale(1);opacity:1"})

    # Dropout 25 %
    j = k - 1
    x = (f'<div class="x {tag}x" style="left:calc({j}*4px);top:0;'
         f'width:var(--tile);height:var(--tile)">✕</div>')
    s = a.scene("Dropout", (
        '<div class="row">'
        + _box(_half(_stack(pool, f"{tag}d1", extra=x, off=4)), "Entraînement")
        + '<div class="op"><span class="chip">Dropout<br>25&nbsp;%</span>'
          '<span class="dim">entraînement ↔ prédiction</span></div>'
        + _box(_half(_stack(pool, off=4)), f"Prédiction → {spec['next']}")
        + "</div>"
        + _caption("Dropout : apprendre sans tricher",
                   "Pendant l'<strong>entraînement</strong>, 25 % des valeurs sont éteintes au hasard pour que "
                   "le réseau ne dépende pas d'un seul détail. Pendant la <strong>prédiction</strong> "
                   "(ici), tout reste allumé.")))
    dim = {0: "filter:none", 25: "filter:none", 35: "filter:grayscale(1) brightness(.35)",
           75: "filter:grayscale(1) brightness(.35)", 85: "filter:none", 100: "filter:none"}
    for i in (k - 1, k - 3):
        if i >= 0:
            a.animate(s, f".{tag}d1:nth-child({i + 1})", dim)
    a.animate(s, f".{tag}x", {0: "opacity:0", 25: "opacity:0", 35: "opacity:1", 75: "opacity:1",
                              85: "opacity:0", 100: "opacity:0"})


BLOCK1 = {
    "tag": "a", "filters": 32, "in_channels": 3, "next": "Bloc 2",
    "layers": {"conv1": "conv2d", "bn": "batch_normalization", "conv2": "conv2d_1", "pool": "max_pooling2d"},
    "dims": ("100×100", "98×98", "96×96", "48×48"),
    "text": {
        "conv1": ("Conv2D n°1 : 32 filtres 3×3",
                  "Chaque filtre est une petite loupe <strong>3×3</strong> qui glisse sur toute l'image. "
                  "Là où il reconnaît son motif (un bord, un contraste…), la carte s'allume en "
                  "<strong>jaune</strong>. Ce sont les vraies réponses du modèle à votre image."),
        "bn": ("Normalisation : des valeurs à la même échelle",
               "À gauche, les cartes n'ont pas la même échelle : certaines sont presque éteintes. "
               "La normalisation les remet <strong>à la même échelle</strong> (moyenne ≈ 0, écart-type ≈ 1) : "
               "la taille ne change pas, mais l'apprentissage devient <strong>plus stable</strong>."),
        "conv2": ("Conv2D n°2 : combiner les contours",
                  "Les nouveaux filtres regardent <strong>les 32 cartes à la fois</strong> : ils combinent "
                  "les bords simples en contours plus nets. On perd 1 pixel de chaque côté : 98 → 96."),
        "pool": ("MaxPooling : garder l'essentiel",
                 "Dans chaque carré de <strong>2×2 pixels</strong>, on ne garde que la valeur la plus forte. "
                 "Les cartes sont <strong>2 fois plus petites</strong> mais gardent les contours importants."),
    },
}

BLOCK2 = {
    "tag": "b", "filters": 64, "in_channels": 32, "next": "Bloc 3",
    "layers": {"conv1": "conv2d_2", "bn": "batch_normalization_1", "conv2": "conv2d_3", "pool": "max_pooling2d_1"},
    "dims": ("48×48", "46×46", "44×44", "22×22"),
    "text": {
        "conv1": ("Conv2D n°1 : 64 filtres 3×3×32",
                  "Chaque filtre lit <strong>les 32 cartes du Bloc 1 en même temps</strong> et cherche des "
                  "assemblages de contours : des <strong>textures</strong> (peau lisse, stries, petits points). "
                  "Il y a maintenant <strong>64 filtres</strong>, deux fois plus qu'au Bloc 1."),
        "bn": ("Normalisation des 64 cartes",
               "Comme au Bloc 1, chaque carte est remise <strong>à la même échelle</strong> avant l'étape "
               "suivante, pour que les 64 filtres apprennent au même rythme."),
        "conv2": ("Conv2D n°2 : des motifs plus complets",
                  "Le deuxième passage combine les textures entre elles : les cartes réagissent à des "
                  "<strong>zones entières</strong> du fruit plutôt qu'à de simples traits. 46 → 44 pixels."),
        "pool": ("MaxPooling : 44 → 22",
                 "On garde la plus forte valeur de chaque carré 2×2 : les cartes ne font plus que "
                 "<strong>22×22</strong>, mais chacune de leurs cases résume maintenant une zone "
                 "de <strong>16×16 pixels</strong> de votre photo."),
    },
}

BLOCK3 = {
    "tag": "c", "filters": 128, "in_channels": 64, "next": "Bloc 4",
    "layers": {"conv1": "conv2d_4", "bn": "batch_normalization_2", "conv2": "conv2d_5", "pool": "max_pooling2d_2"},
    "dims": ("22×22", "20×20", "18×18", "9×9"),
    "text": {
        "conv1": ("Conv2D n°1 : 128 filtres 3×3×64",
                  "Chaque filtre combine les <strong>64 cartes de textures</strong> du Bloc 2. Une seule case "
                  "couvre maintenant un large morceau du fruit : les filtres réagissent à des "
                  "<strong>parties de forme</strong> (un bord arrondi, une extrémité, la queue)."),
        "bn": ("Normalisation des 128 cartes",
               "Avec 128 filtres en parallèle, garder les valeurs <strong>à la même échelle</strong> est "
               "encore plus important pour que l'apprentissage reste stable."),
        "conv2": ("Conv2D n°2 : assembler la silhouette",
                  "Le deuxième passage relie ces morceaux : les cartes s'allument sur la "
                  "<strong>silhouette</strong> du fruit (ronde, allongée, ovale) plutôt que sur des détails. "
                  "Les cartes sont petites (18×18) : chaque carré visible est un « gros pixel »."),
        "pool": ("MaxPooling : 18 → 9",
                 "Il ne reste que <strong>9×9</strong> cases par carte, mais chacune résume une zone de "
                 "<strong>36×36 pixels</strong>, plus d'un tiers de votre photo : le réseau raisonne "
                 "maintenant sur la <strong>forme globale</strong>."),
    },
}

BLOCK1_LAYERS = ["conv2d", "batch_normalization", "conv2d_1", "max_pooling2d"]
BLOCK2_LAYERS = ["max_pooling2d", "conv2d_2", "batch_normalization_1", "conv2d_3", "max_pooling2d_1"]
BLOCK3_LAYERS = ["max_pooling2d_1", "conv2d_4", "batch_normalization_2", "conv2d_5", "max_pooling2d_2"]
BLOCK4_LAYERS = ["max_pooling2d_2", "conv2d_6", "batch_normalization_3", "dropout_3"]


def _rgb_channels(image_array):
    img = (np.clip(image_array[0], 0, 1) * 255).astype(np.uint8)
    channels = []
    for c, tint in enumerate([(1, .25, .25), (.25, 1, .25), (.3, .45, 1)]):
        ch = img[..., c:c + 1].astype(np.float32) * np.array(tint, dtype=np.float32)
        channels.append(_png_b64(Image.fromarray(np.clip(ch, 0, 255).astype(np.uint8))))
    return _png_b64(Image.fromarray(img)), channels


def render_block1(image_array, acts, k=6):
    """HTML animé du Bloc 1 à partir de l'image (1,100,100,3) et de ses activations réelles."""
    rgb_src, channels = _rgb_channels(image_array)
    a = Anim(step_seconds=4.2)

    # Entrée : l'image se sépare en 3 canaux R, V, B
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

    _conv_block(a, BLOCK1, acts, channels, k)
    return a.render()


def _receptive_scene(a, rgb_src, in_maps, rf_from, rf_to, d_in, n_in, title, text):
    """Scène d'entrée d'un bloc profond : les cartes reçues + ce que « voit » un pixel."""
    sq = lambda px: f"calc(var(--tile)*{px / 100:.3f})"
    s = a.scene("Entrée", (
        '<div class="row">'
        + _box(_stack(in_maps, off=4), f"{d_in}×{n_in}")
        + _op("1 case =")
        + _box(f'<div class="stack" style="--n:0;overflow:hidden;border-radius:6px">'
               f'<img class="lay" style="--i:0" src="{rgb_src}" alt=""><div class="rf"></div></div>',
               f"{rf_from}×{rf_from} → {rf_to}×{rf_to} px")
        + "</div>" + _caption(title, text)))
    a.animate(s, ".rf", {
        0: f"width:{sq(rf_from)};height:{sq(rf_from)};opacity:0",
        12: f"width:{sq(rf_from)};height:{sq(rf_from)};opacity:1",
        30: f"width:{sq(rf_from)};height:{sq(rf_from)};opacity:1",
        70: f"width:{sq(rf_to)};height:{sq(rf_to)};opacity:1",
        100: f"width:{sq(rf_to)};height:{sq(rf_to)};opacity:1"})


def render_block2(image_array, acts, k=6):
    """HTML animé du Bloc 2 : il part des 32 cartes 48×48 produites par le Bloc 1."""
    rgb_src, _ = _rgb_channels(image_array)
    in_maps = _input_maps(acts["max_pooling2d"], k)
    a = Anim(step_seconds=4.2)
    _receptive_scene(
        a, rgb_src, in_maps, 6, 16, "48×48", 32,
        "Le Bloc 2 part des 32 cartes du Bloc 1",
        "Les cartes sont plus petites (48×48), mais chaque case « voit » déjà un carré de "
        "<strong>6×6 pixels</strong> de votre photo. À la fin de ce bloc, ce sera "
        "<strong>16×16 pixels</strong> : le réseau passe des contours aux <strong>textures</strong>.")
    _conv_block(a, BLOCK2, acts, in_maps, k)
    return a.render()


def render_block3(image_array, acts, k=6):
    """HTML animé du Bloc 3 : il part des 64 cartes 22×22 produites par le Bloc 2."""
    rgb_src, _ = _rgb_channels(image_array)
    in_maps = _input_maps(acts["max_pooling2d_1"], k)
    a = Anim(step_seconds=4.2)
    _receptive_scene(
        a, rgb_src, in_maps, 16, 36, "22×22", 64,
        "Le Bloc 3 part des 64 cartes du Bloc 2",
        "Chaque case des cartes 22×22 « voit » un carré de <strong>16×16 pixels</strong> de votre photo. "
        "À la fin de ce bloc, ce sera <strong>36×36 pixels</strong> : assez pour reconnaître des "
        "<strong>morceaux de forme</strong> du fruit.")
    _conv_block(a, BLOCK3, acts, in_maps, k)
    return a.render()


def render_block4(image_array, acts, k=6):
    """HTML animé du Bloc 4 : une seule convolution (256 filtres), BatchNorm, Dropout, sans pooling."""
    rgb_src, _ = _rgb_channels(image_array)
    in_maps = _input_maps(acts["max_pooling2d_2"], k)
    a = Anim(step_seconds=4.2)
    more = '<span class="dim" style="position:absolute;right:-6px;bottom:-6px">×256</span>'

    _receptive_scene(
        a, rgb_src, in_maps, 36, 52, "9×9", 128,
        "Le Bloc 4 part des 128 cartes du Bloc 3",
        "Les cartes ne font plus que 9×9, mais chaque case « voit » déjà <strong>36×36 pixels</strong>. "
        "Après la dernière convolution, ce sera <strong>52×52 pixels</strong> : la moitié de votre "
        "photo. Chaque case peut alors juger un <strong>fruit presque entier</strong>.")

    c = acts["conv2d_6"]
    picks = most_active_channels(c, k)
    conv = [feature_map_to_png(c[..., j]) for j in picks]
    conv_shared = [feature_map_to_png(c[..., j], shared_scale(c, picks)) for j in picks]
    bn_act = acts["batch_normalization_3"]
    bn = [feature_map_to_png(bn_act[..., j], shared_scale(bn_act, picks)) for j in picks]

    # Conv2D 256 filtres
    s = a.scene("Conv2D", (
        '<div class="row">'
        + _box(_stack(in_maps, off=4, extra='<div class="kern dk1"></div>'), "9×9×128")
        + _op("Conv2D<br>256 filtres 3×3")
        + _box(_stack(conv, "do1", extra=more), "7×7×256")
        + "</div>"
        + _caption("Conv2D : 256 filtres 3×3×128",
                   "La dernière convolution a <strong>256 filtres</strong>, chacun lisant les 128 cartes du "
                   "Bloc 3. Ce sont les détecteurs les plus <strong>spécialisés</strong> du réseau : une "
                   "courbe de banane, une peau d'avocat, une couleur de citron… Il ne reste que 7×7 cases.")))
    a.animate(s, ".dk1", _scan_frames(rows=3), "linear")
    for i in range(k):
        a.animate(s, f".do1:nth-child({i + 1})",
                  _reveal_frames() if i == k - 1 else _appear_frames(i, k - 1, 10, 60),
                  "linear" if i == k - 1 else "ease-out")

    # BatchNorm
    s = a.scene("BatchNorm", (
        '<div class="row">'
        + _box(_stack(conv_shared), "7×7×256")
        + _op("Batch<br>Normalization")
        + _box(_stack(bn, "db1"), "7×7×256")
        + "</div>"
        + _caption("Normalisation des 256 cartes",
                   "Une dernière fois, les cartes sont remises <strong>à la même échelle</strong>. Ici, "
                   "<strong>pas de MaxPooling</strong> : les cartes 7×7 sont déjà assez petites, on garde "
                   "toutes leurs cases pour l'étape suivante.")))
    for i in range(k):
        a.animate(s, f".db1:nth-child({i + 1})", {
            0: "opacity:0;transform:translateX(-30px)", 20 + i * 6: "opacity:0;transform:translateX(-30px)",
            32 + i * 6: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # Les cartes les plus fortes (ce que la Moyenne Globale va résumer)
    out = acts["dropout_3"]
    means = out.reshape(-1, out.shape[-1]).mean(axis=0)
    top = list(np.argsort(means)[::-1][:k])
    top_scale = shared_scale(out, top)
    tiles = "".join(
        f'<div class="box tp" style="gap:4px"><div class="stack" style="--n:0;--tile:var(--half)">'
        f'<img class="lay" style="--i:0" src="{feature_map_to_png(out[..., j], top_scale)}" alt=""></div>'
        f'<span class="dim" style="text-align:center;line-height:1.3">n°{j + 1}<br>moy. {means[j]:.2f}</span>'
        f'</div>' for j in top)
    s = a.scene("Les plus fortes", (
        f'<div class="row" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(70px,1fr));'
        f'gap:10px;justify-items:center;max-width:680px">{tiles}</div>'
        + _caption("Les 6 cartes les plus allumées pour votre image",
                   "Sous chaque carte : son numéro et sa <strong>valeur moyenne</strong> sur les 7×7 cases. "
                   "Ce sont ces moyennes que l'étape suivante, la <strong>Moyenne Globale</strong>, va utiliser "
                   "pour résumer les 256 cartes en <strong>256 nombres</strong>.")))
    for i in range(k):
        a.animate(s, f".tp:nth-child({i + 1})", {
            0: "opacity:0;transform:translateY(8px)", 8 + i * 8: "opacity:0;transform:translateY(8px)",
            18 + i * 8: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # Dropout
    x = (f'<div class="x dx" style="left:calc({k - 1}*4px);top:0;width:var(--tile);height:var(--tile)">✕</div>')
    s = a.scene("Dropout", (
        '<div class="row">'
        + _box(_half(_stack(bn, "dd1", extra=x, off=4)), "Entraînement")
        + '<div class="op"><span class="chip">Dropout<br>25&nbsp;%</span>'
          '<span class="dim">entraînement ↔ prédiction</span></div>'
        + _box(_half(_stack(bn, off=4)), "Prédiction → Moyenne")
        + "</div>"
        + _caption("Dropout : apprendre sans tricher",
                   "Comme dans les autres blocs, 25 % des valeurs sont éteintes au hasard pendant "
                   "l'<strong>entraînement</strong> seulement. Pour votre prédiction, les 256 cartes 7×7 "
                   "passent toutes à l'étape suivante.")))
    dim = {0: "filter:none", 25: "filter:none", 35: "filter:grayscale(1) brightness(.35)",
           75: "filter:grayscale(1) brightness(.35)", 85: "filter:none", 100: "filter:none"}
    for i in (k - 1, k - 3):
        a.animate(s, f".dd1:nth-child({i + 1})", dim)
    a.animate(s, ".dx", {0: "opacity:0", 25: "opacity:0", 35: "opacity:1", 75: "opacity:1",
                         85: "opacity:0", 100: "opacity:0"})
    return a.render()


# ----------------------------------------------------------------------------
# Zoom sur un filtre du premier Conv2D
# ----------------------------------------------------------------------------

FILTER_CSS = """
.cv .g3{display:grid;grid-template-columns:repeat(3,var(--cellw));gap:2px;padding:3px;border-radius:6px;background:#fff;
  border:1px solid #dfe9d6}
.cv .g3 span{width:var(--cellw);height:var(--cell);display:flex;align-items:center;justify-content:center;
  font:600 var(--fs)/1 "Source Code Pro",monospace;color:#111827!important;border-radius:3px}
.cv .gl{font-size:12px;font-weight:600;text-align:center;margin-top:3px;color:#374151!important}
.cv .trio{display:flex;gap:6px;flex-wrap:wrap;justify-content:center}
.cv .calc{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;width:100%}
.cv .sym{font:700 22px/1 sans-serif;color:var(--g)!important}
.cv .res{background:#fff;border:2px solid var(--g);border-radius:10px;padding:8px 12px;text-align:center;
  font-size:13.5px;line-height:1.6;color:#1f2937!important}
.cv .res b{font-family:"Source Code Pro",monospace;color:var(--g)!important}
.cv .big{font:700 20px/1.2 "Source Code Pro",monospace;color:#a16207!important}
.cv .spot{position:absolute;border:2px solid #facc15;box-shadow:0 0 0 2px rgba(0,0,0,.35);border-radius:2px}
.cv{--cell:30px;--cellw:40px;--fs:10.5px}
@media (max-width:520px){.cv{--cell:22px;--cellw:26px;--fs:7.6px}.cv .trio{gap:4px}.cv .g3{gap:1px;padding:2px}.cv .sym{font-size:17px}}
"""


def filter_patch_png(kernel_f):
    """Filtre 3×3×3 -> petite image RGB (poids normalisés : clair = positif, sombre = négatif)."""
    lim = max(abs(kernel_f).max(), 1e-6)
    rgb = ((kernel_f / lim) * 0.5 + 0.5).clip(0, 1)
    return _png_b64(Image.fromarray((rgb * 255).astype(np.uint8)))


def render_filter_gallery(kernel, selected):
    """Les 32 filtres appris du premier Conv2D, le filtre choisi mis en évidence."""
    tiles = []
    for f in range(kernel.shape[-1]):
        on = f == selected
        border = "3px solid #284718" if on else "1px solid #d1d5db"
        tiles.append(
            f'<figure style="margin:0;text-align:center"><img src="{filter_patch_png(kernel[..., f])}" '
            f'style="width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:5px;display:block;'
            f'outline:{border};outline-offset:1px" alt="filtre {f + 1}"><figcaption style="font-size:11px;'
            f'margin-top:3px;color:{"#284718" if on else "#6b7280"}!important;font-weight:{700 if on else 400}">'
            f'#{f + 1}</figcaption></figure>')
    return ('<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(38px,1fr));gap:8px;'
            f'max-width:760px">{"".join(tiles)}</div>')


def _grid3(values, colors, label):
    cells = "".join(f'<span style="background:{c}">{(0.0 if abs(v) < 0.005 else v):.2f}</span>'.replace("-", "−")
                    for v, c in zip(values.flatten(), colors.flatten()))
    return f'<div><div class="g3">{cells}</div><div class="gl">{label}</div></div>'


def _weight_colors(w, lim):
    out = np.empty(w.shape, dtype=object)
    for idx, v in np.ndenumerate(w):
        a = min(1.0, abs(v) / lim) * 0.75 + 0.08
        out[idx] = f"rgba(34,197,94,{a:.2f})" if v >= 0 else f"rgba(192,38,211,{a:.2f})"
    return out


def _pixel_colors(p, ch):
    base = [(239, 68, 68), (34, 197, 94), (59, 130, 246)][ch]
    out = np.empty(p.shape, dtype=object)
    for idx, v in np.ndenumerate(p):
        out[idx] = f"rgba({base[0]},{base[1]},{base[2]},{0.12 + 0.7 * float(v):.2f})"
    return out


def pick_teaching_filter(image_array, fmaps):
    """Filtre par défaut : une réponse riche (variance) dont le point le plus fort tombe sur
    une zone contrastée (bord, fruit), pour que le calcul affiché soit parlant."""
    best, best_score = 0, -1.0
    for f in range(fmaps.shape[-1]):
        fm = fmaps[..., f]
        if fm.max() <= 0:
            continue
        i, j = np.unravel_index(int(np.argmax(fm)), fm.shape)
        patch_std = float(image_array[0, i:i + 3, j:j + 3, :].std())
        score = float(fm.std()) * patch_std
        if score > best_score:
            best, best_score = f, score
    return best


def filter_computation(image_array, kernel, bias, f, fmap):
    """Calcul réel à la position où le filtre réagit le plus fort."""
    i, j = np.unravel_index(int(np.argmax(fmap)), fmap.shape)
    patch = image_array[0, i:i + 3, j:j + 3, :]
    w = kernel[..., f]
    z = float((patch * w).sum() + bias[f])
    return {"i": int(i), "j": int(j), "patch": patch, "w": w, "sum": float((patch * w).sum()),
            "bias": float(bias[f]), "z": z, "out": max(z, 0.0), "model_out": float(fmap[i, j])}


def render_filter_zoom(image_array, kernel, bias, f, fmap):
    """Animation en 4 étapes : le filtre, son balayage, le calcul exact, le résultat."""
    names = ["R", "V", "B"]
    rgb_src, _ = _rgb_channels(image_array)
    out_src = feature_map_to_png(fmap)
    c = filter_computation(image_array, kernel, bias, f, fmap)
    w = c["w"]
    lim = float(abs(kernel).max())
    a = Anim(step_seconds=5.0)

    # 1. Le filtre
    wgrids = "".join(_grid3(w[..., ch], _weight_colors(w[..., ch], lim), f"poids {names[ch]}") for ch in range(3))
    s = a.scene("Le filtre", (
        '<div class="row">'
        + _box(f'<div class="stack" style="--n:0"><img class="lay" style="--i:0" '
               f'src="{filter_patch_png(w)}" alt=""></div>', f"filtre n°{f + 1} · 3×3×3")
        + _op("27 poids")
        + f'<div class="box"><div class="trio fz1">{wgrids}</div></div>'
        + "</div>"
        + _caption(f"Le filtre n°{f + 1} : 27 nombres appris",
                   "Un filtre, c'est <strong>3×3 poids pour chaque couleur</strong> (rouge, vert, bleu), appris "
                   "pendant l'entraînement. <strong style='color:#15803d'>Vert</strong> = poids positif "
                   "(« j'aime cette couleur ici »), <strong style='color:#a21caf'>violet</strong> = poids "
                   "négatif (« je n'aime pas »).")))
    a.animate(s, ".fz1", {0: "opacity:0;transform:scale(.9)", 15: "opacity:0;transform:scale(.9)",
                          35: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # 2. Le balayage
    s = a.scene("Il glisse", (
        '<div class="row">'
        + _box(f'<div class="stack" style="--n:0"><img class="lay" style="--i:0" src="{rgb_src}" alt="">'
               f'<div class="kern fzk"></div></div>', "votre image 100×100")
        + _op(f"filtre n°{f + 1}")
        + _box(f'<div class="stack" style="--n:0"><img class="lay fzo" style="--i:0" src="{out_src}" alt=""></div>',
               "carte 98×98")
        + "</div>"
        + _caption("Le filtre glisse sur toute l'image",
                   "À chaque position, le filtre calcule <strong>un seul nombre</strong>, qui devient un pixel "
                   "de la carte de droite. 98×98 positions = 98×98 pixels. Jaune = le motif du filtre est "
                   "très présent à cet endroit.")))
    a.animate(s, ".fzk", _scan_frames(), "linear")
    a.animate(s, ".fzo", _reveal_frames(), "linear")

    # 3. Le calcul exact à la position la plus forte
    pgrids = "".join(_grid3(c["patch"][..., ch], _pixel_colors(c["patch"][..., ch], ch), f"pixels {names[ch]}")
                     for ch in range(3))
    wgrids2 = "".join(_grid3(w[..., ch], _weight_colors(w[..., ch], lim), f"poids {names[ch]}") for ch in range(3))
    pct = lambda v: f"calc(var(--tile)*{v / 100:.3f})"
    spot = (f'<div class="spot" style="left:{pct(c["j"])};top:{pct(c["i"])};'
            f'width:{pct(3)};height:{pct(3)};min-width:6px;min-height:6px"></div>')
    sign = "+" if c["bias"] >= 0 else "−"
    relu = "positif : on le garde" if c["z"] > 0 else "négatif : ReLU le remplace par 0"
    s = a.scene("Le calcul", (
        '<div class="calc">'
        + _box(f'<div class="stack" style="--n:0;--tile:calc(var(--half)*1.4)"><img class="lay" style="--i:0" '
               f'src="{rgb_src}" alt="">{spot}</div>', f"position ({c['i']}, {c['j']})")
        + f'<div class="trio fz2">{pgrids}</div><span class="sym fz3">×</span>'
        + f'<div class="trio fz3">{wgrids2}</div><span class="sym fz4">=</span>'
        + f'<div class="res fz4">Σ (pixel × poids) = <b>{c["sum"]:.3f}</b><br>'
          f'+ biais = <b>{c["sum"]:.3f} {sign} {abs(c["bias"]):.3f}</b><br>'
          f'= <span class="big">{c["z"]:.3f}</span><br><small>{relu}</small></div>'
        + "</div>"
        + _caption("Le calcul à une position (vrais nombres)",
                   "On multiplie chacun des <strong>27 pixels</strong> sous le filtre par le poids correspondant, "
                   "on additionne tout, on ajoute le biais, puis <strong>ReLU</strong> garde le résultat s'il est "
                   "positif. " + (
                       "C'est ici que ce filtre réagit <strong>le plus fort</strong> dans votre image."
                       if c["out"] > 0 else
                       "Ce filtre ne réagit <strong>nulle part</strong> dans votre image : toutes ses sommes sont "
                       "négatives, donc sa carte est entièrement éteinte. Essayez un autre filtre !"))))
    for n, (t0, t1) in enumerate([(5, 20), (25, 38), (45, 58)], start=2):
        a.animate(s, f".fz{n}", {0: "opacity:0", t0: "opacity:0", t1: "opacity:1", 100: "opacity:1"})

    # 4. Le résultat
    s = a.scene("Résultat", (
        '<div class="row">'
        + _box(f'<div class="stack" style="--n:0"><img class="lay" style="--i:0" src="{rgb_src}" alt=""></div>',
               "avant")
        + _op(f"filtre n°{f + 1}")
        + _box(f'<div class="stack" style="--n:0"><img class="lay" style="--i:0" src="{out_src}" alt=""></div>',
               "après")
        + "</div>"
        + _caption("Ce que ce filtre fait à votre image",
                   "Le filtre transforme la photo en une <strong>carte de réponses</strong> : il fait ressortir "
                   "son motif et éteint le reste. Les 31 autres filtres du Bloc 1 font la même chose avec "
                   "<strong>leurs propres poids</strong> : choisissez-en un autre ci-dessus pour comparer.")))
    html = a.render()
    return html.replace("<style>", "<style>" + FILTER_CSS.replace(".cv", f"#{a.id}"), 1), c


# ----------------------------------------------------------------------------
# Moyenne Globale (Global Average Pooling)
# ----------------------------------------------------------------------------

GAP_LAYERS = ["dropout_3", "global_average_pooling2d"]

GAP_CSS = """
.cv .g7{display:grid;grid-template-columns:repeat(7,var(--c7w));gap:2px;padding:3px;background:#fff;
  border:1px solid #dfe9d6;border-radius:6px}
.cv .g7 span{width:var(--c7w);height:var(--c7h);display:flex;align-items:center;justify-content:center;
  font:600 var(--f7)/1 "Source Code Pro",monospace;border-radius:3px}
.cv .res{background:#fff;border:2px solid var(--g);border-radius:10px;padding:8px 12px;text-align:center;
  font-size:13.5px;line-height:1.6;color:#1f2937!important}
.cv .res b{font-family:"Source Code Pro",monospace;color:var(--g)!important}
.cv .big{font:700 20px/1.2 "Source Code Pro",monospace;color:#a16207!important}
.cv .mini{display:grid;grid-template-columns:repeat(auto-fit,minmax(64px,1fr));gap:10px;width:100%;max-width:640px}
.cv .mi{position:relative;display:flex;flex-direction:column;align-items:center;gap:6px}
.cv .mi .sq{position:relative;width:var(--half);height:var(--half)}
.cv .mi img{position:absolute;inset:0;width:100%;height:100%;border-radius:5px;image-rendering:pixelated}
.cv .mi .val{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;border-radius:50%;
  font:700 12px/1 "Source Code Pro",monospace;color:#fff!important;opacity:0}
.cv .strip{width:100%;max-width:820px;height:120px;padding:8px;background:#fff;border:1px solid #dfe9d6;
  border-radius:8px;box-sizing:border-box}
.cv .plot{position:relative;display:flex;gap:1px;height:100%}
.cv .plot i{flex:1;min-width:0;position:relative;height:100%}
.cv .plot b{position:absolute;left:0;right:0;border-radius:1px}
.cv .zero{position:absolute;left:0;right:0;height:1px;background:#6b7280}
.cv .tops{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-top:8px}
.cv{--c7w:40px;--c7h:26px;--f7:10.5px}
@media (max-width:520px){.cv{--c7w:31px;--c7h:22px;--f7:7.8px}.cv .strip{height:90px;padding:5px}}
"""


def _viridis_css(v, lo, hi):
    t = 0.0 if hi - lo < 1e-9 else float(np.clip((v - lo) / (hi - lo), 0, 1))
    r, g, b = (_COLORMAP(t)[:3] * np.array([255, 255, 255])).astype(int)
    ink = "#fff" if t < 0.55 else "#111827"
    return f"rgb({r},{g},{b})", ink


def render_gap(acts, k=6):
    """Animation de la Moyenne Globale à partir des 256 cartes 7×7 réelles."""
    maps = acts["dropout_3"]
    gap = acts["global_average_pooling2d"]
    order = list(np.argsort(gap)[::-1])
    top = order[:k]
    a = Anim(step_seconds=4.8)
    scale = shared_scale(maps, top)
    srcs = [feature_map_to_png(maps[..., j], scale) for j in top]

    # 1. Les 256 cartes
    s = a.scene("256 cartes", (
        '<div class="row">'
        + _box(_stack(srcs, "ga"), "7×7×256")
        + _op("Moyenne<br>globale")
        + _box('<div class="stack" style="--n:0;display:flex;align-items:center;justify-content:center">'
               '<span class="big" style="font-size:28px">256</span></div>', "256 nombres")
        + "</div>"
        + _caption("Le Bloc 4 a produit 256 cartes de 7×7",
                   "Cela fait <strong>12 544 valeurs</strong>. C'est trop pour décider directement : la "
                   "Moyenne Globale va résumer <strong>chaque carte en un seul nombre</strong>.")))
    for i in range(k):
        a.animate(s, f".ga:nth-child({i + 1})", _appear_frames(i, k, 5, 55), "ease-out")

    # 2. Une carte -> un nombre (vraies valeurs)
    j = top[0]
    m = maps[..., j]
    lo, hi = float(m.min()), float(m.max())
    cells = []
    for v in m.flatten():
        bg, ink = _viridis_css(v, lo, hi)
        cells.append(f'<span style="background:{bg};color:{ink}!important">{v:.2f}</span>'.replace("-", "−"))
    s = a.scene("Une carte", (
        '<div class="calc" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:12px">'
        + f'<div class="box"><div class="g7 gb">{"".join(cells)}</div><span class="dim">carte n°{j + 1} · 49 valeurs</span></div>'
        + '<span class="big gc" style="color:var(--g)!important">→</span>'
        + f'<div class="res gc">somme des 49 valeurs = <b>{float(m.sum()):.2f}</b><br>'
          f'÷ 49 = <span class="big">{float(gap[j]):.3f}</span></div>'.replace("-", "−")
        + "</div>"
        + _caption("Une carte devient un nombre : sa moyenne",
                   f"Voici les <strong>49 vraies valeurs</strong> de la carte n°{j + 1}, la plus allumée pour "
                   "votre image. On les additionne et on divise par 49. Où que le motif apparaisse dans la "
                   "carte, sa <strong>force moyenne</strong> est la même : la position n'a plus d'importance.")))
    a.animate(s, ".gb", {0: "opacity:0;transform:scale(.95)", 10: "opacity:0;transform:scale(.95)",
                         30: "opacity:1;transform:none", 100: "opacity:1;transform:none"})
    a.animate(s, ".gc", {0: "opacity:0", 45: "opacity:0", 60: "opacity:1", 100: "opacity:1"})

    # 3. Toutes les cartes se réduisent à leur moyenne
    glo, ghi = float(gap.min()), float(gap.max())
    items = []
    for n, j in enumerate(top):
        bg, ink = _viridis_css(gap[j], glo, ghi)
        items.append(
            f'<div class="mi"><div class="sq"><img class="gi{n}" src="{srcs[n]}" alt="">'
            f'<span class="val gv{n}" style="background:{bg};color:{ink}!important">{gap[j]:.2f}</span></div>'
            f'<span class="dim">n°{j + 1}</span></div>')
    s = a.scene("Toutes", (
        f'<div class="mini">{"".join(items)}</div>'
        + _caption("Et ainsi pour les 256 cartes",
                   "Chaque carte 7×7 se réduit à <strong>sa moyenne</strong>. Une moyenne élevée veut dire "
                   "« cette caractéristique est très présente » ; une moyenne <strong>négative</strong> veut "
                   "dire qu'elle est plutôt <strong>absente</strong> de votre image.")))
    for n in range(k):
        t = 15 + n * 9
        a.animate(s, f".gi{n}", {0: "opacity:1;transform:none", t: "opacity:1;transform:none",
                                 t + 12: "opacity:0;transform:scale(.3)", 100: "opacity:0;transform:scale(.3)"})
        a.animate(s, f".gv{n}", {0: "opacity:0;transform:scale(.5)", t + 6: "opacity:0;transform:scale(.5)",
                                 t + 14: "opacity:1;transform:none", 100: "opacity:1;transform:none"})

    # 4. Le vecteur de 256 nombres
    span = max(ghi, 0) - min(glo, 0) or 1.0
    zero_pct = 100 * (0 - min(glo, 0)) / span
    bars = []
    top5 = set(order[:5])
    for i, v in enumerate(gap):
        h = 100 * abs(v) / span
        col = "#a16207" if i in top5 else ("#8fbf74" if v >= 0 else "#c4b5fd")
        bottom = zero_pct if v >= 0 else zero_pct - h
        bars.append(f'<i><b style="bottom:{bottom:.2f}%;height:{max(h, 0.6):.2f}%;background:{col}"></b></i>')
    tops = "".join(f'<span class="dim">n°{j + 1} : {gap[j]:.2f}</span>' for j in order[:5])
    s = a.scene("256 nombres", (
        f'<div class="box" style="width:100%"><div class="strip gs"><div class="plot">{"".join(bars)}'
        f'<span class="zero" style="bottom:{zero_pct:.2f}%"></span></div></div>'
        f'<div class="tops">{tops}</div></div>'
        + _caption("Le résumé de votre image : 256 nombres",
                   "Chaque barre est la moyenne d'une carte : <strong style='color:#4d7c0f'>vert</strong> au-dessus "
                   "de zéro, <strong style='color:#7c3aed'>violet</strong> en dessous, et en "
                   "<strong style='color:#a16207'>doré</strong> les 5 plus fortes. C'est ce vecteur que "
                   "l'étape suivante utilise pour <strong>choisir le fruit</strong>.")))
    a.animate(s, ".gs", {0: "clip-path:inset(0 100% 0 0)", 10: "clip-path:inset(0 100% 0 0)",
                         60: "clip-path:inset(0 0 0 0)", 100: "clip-path:inset(0 0 0 0)"}, "linear")
    html = a.render()
    return html.replace("<style>", "<style>" + GAP_CSS.replace(".cv", f"#{a.id}"), 1)


# ----------------------------------------------------------------------------
# Classification finale (couches denses + softmax)
# ----------------------------------------------------------------------------

CLASSIFIER_LAYERS = ["global_average_pooling2d", "dense", "batch_normalization_4", "dense_1",
                     "batch_normalization_5", "dense_2"]

CLS_CSS = """
.cv .net{width:100%;max-width:620px;margin:0 auto}
.cv .net .pane{position:relative;width:100%;aspect-ratio:600/250}
.cv .net .pane img{position:absolute;inset:0;width:100%;height:100%;display:block}
.cv .net .nd{position:absolute;width:clamp(10px,2.7vw,16px);aspect-ratio:1;border-radius:50%;
  border:1.5px solid #fff;box-shadow:0 0 0 1px #cbd5c0;transform:translate(-50%,-50%)}
.cv .net .lbls{position:relative;height:22px}
.cv .net .lbls span{position:absolute;transform:translateX(-50%);top:4px;font-size:13px;font-weight:700;
  white-space:nowrap;color:#284718!important}
.cv .sm{display:grid;grid-template-columns:auto 1fr auto;gap:6px 10px;align-items:center;width:100%;max-width:620px}
.cv .sm .fr{font-size:15px;font-weight:600;white-space:nowrap;color:#1f2937!important}
.cv .sm .track{height:18px;background:#eef2ea;border-radius:9px;position:relative;overflow:hidden}
.cv .sm .bar{position:absolute;top:0;bottom:0;border-radius:9px}
.cv .sm .num{font:600 12.5px "Source Code Pro",monospace;color:#1f2937!important;white-space:nowrap;text-align:right}
.cv .zl{position:absolute;top:-2px;bottom:-2px;width:2px;background:#6b7280}
.cv .win{display:flex;flex-direction:column;align-items:center;gap:4px;padding:14px 26px;border-radius:16px;
  background:#fff;border:2px solid var(--g)}
.cv .win .em{font-size:56px;line-height:1}
.cv .win .nm{font-size:22px;font-weight:700;color:var(--g)!important}
.cv .win .pc{font:700 26px "Source Code Pro",monospace;color:#a16207!important}
@media (max-width:520px){.cv .sm .fr{font-size:13px}.cv .sm .num{font-size:11px}.cv .win .em{font-size:44px}}
"""


def _net_svg(left_vals, right_vals, W, left_label, right_label, cls):
    """Schéma : quelques neurones de chaque couche et les vrais poids qui les relient.

    st.html retire les balises <svg> : les liaisons sont donc une image SVG (data URL)
    et les neurones des pastilles HTML positionnées en %, animables une par une.
    """
    nl, nr = len(left_vals), len(right_vals)
    w_, h_ = 600, 250
    xl, xr = 120, 480
    yl = [20 + i * (h_ - 40) / max(nl - 1, 1) for i in range(nl)]
    yr = [20 + i * (h_ - 40) / max(nr - 1, 1) for i in range(nr)]
    lim = float(np.abs(W).max()) or 1.0
    lines = []
    for i in range(nl):
        for j in range(nr):
            wv = float(W[i, j])
            col = "#22c55e" if wv >= 0 else "#c026d3"
            op = 0.08 + 0.7 * min(1.0, abs(wv) / lim)
            lines.append(f"<line x1='{xl}' y1='{yl[i]:.1f}' x2='{xr}' y2='{yr[j]:.1f}' stroke='{col}' "
                         f"stroke-opacity='{op:.2f}' stroke-width='1.2'/>")
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w_} {h_}'>{''.join(lines)}</svg>"
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

    def nodes(vals, x, ys, tag):
        lo, hi = float(min(vals.min(), 0)), float(vals.max()) or 1.0
        out = []
        for k, (v, y) in enumerate(zip(vals, ys)):
            bg, _ = _viridis_css(v, lo, hi)
            out.append(f'<i class="nd {tag}{k}" style="left:{100 * x / w_:.2f}%;top:{100 * y / h_:.2f}%;'
                       f'background:{bg}"></i>')
        return "".join(out)

    return (f'<div class="net" role="img" aria-label="{left_label} vers {right_label}">'
            f'<div class="pane"><img class="{cls}w" src="{src}" alt="">'
            f'{nodes(left_vals, xl, yl, cls + "l")}{nodes(right_vals, xr, yr, cls + "r")}</div>'
            f'<div class="lbls"><span style="left:{100 * xl / w_:.1f}%">{left_label}</span>'
            f'<span style="left:{100 * xr / w_:.1f}%">{right_label}</span></div></div>')


def _sample(vals, n):
    """Indices à montrer : les plus actifs d'abord, puis d'autres répartis sur la couche."""
    top = list(np.argsort(vals)[::-1][: n // 2])
    rest = [int(i) for i in np.linspace(0, len(vals) - 1, n * 3).astype(int) if i not in top]
    return sorted(top + rest[: n - len(top)])


def render_classifier(acts, weights, classes, emojis):
    """Animation de la classification : 256 -> 512 -> 256 -> 5 scores -> softmax -> décision."""
    gap = acts["global_average_pooling2d"]
    d1, d2 = acts["dense"], acts["dense_1"]
    probs = acts["dense_2"]
    W1, W2, (W3, b3) = weights["dense"][0], weights["dense_1"][0], weights["dense_2"]
    logits = acts["batch_normalization_5"] @ W3 + b3
    a = Anim(step_seconds=4.8)

    # 1. 256 -> 512
    il, ir = _sample(gap, 10), _sample(d1, 12)
    s = a.scene("256 → 512", (
        _net_svg(gap[il], d1[ir], W1[np.ix_(il, ir)], "256 moyennes", "512 neurones", "n1")
        + _caption("Couche dense n°1 : 512 neurones",
                   f"Chaque neurone est relié aux <strong>256 moyennes</strong> par un poids "
                   f"(<strong style='color:#15803d'>vert</strong> = positif, <strong style='color:#a21caf'>violet</strong> "
                   f"= négatif). Il fait la somme pondérée, puis ReLU. Pour votre image, "
                   f"<strong>{int((d1 > 0).sum())} neurones sur 512</strong> s'allument. On n'en montre que quelques-uns.")))
    a.animate(s, ".n1w", {0: "opacity:0", 10: "opacity:0", 45: "opacity:1", 100: "opacity:1"})
    for k in range(12):
        a.animate(s, f".n1r{k}", {0: "opacity:.15", 40 + k * 3: "opacity:.15", 50 + k * 3: "opacity:1", 100: "opacity:1"})

    # 2. 512 -> 256
    jl, jr = _sample(d1, 12), _sample(d2, 10)
    s = a.scene("512 → 256", (
        _net_svg(d1[jl], d2[jr], W2[np.ix_(jl, jr)], "512 neurones", "256 neurones", "n2")
        + _caption("Couche dense n°2 : 256 neurones",
                   f"Les combinaisons sont affinées : <strong>{int((d2 > 0).sum())} neurones sur 256</strong> "
                   "restent allumés. Entre ces deux couches, BatchNorm et Dropout (50 %) jouent le même rôle "
                   "que dans les blocs : stabiliser et éviter d'apprendre par cœur.")))
    a.animate(s, ".n2w", {0: "opacity:0", 10: "opacity:0", 45: "opacity:1", 100: "opacity:1"})
    for k in range(10):
        a.animate(s, f".n2r{k}", {0: "opacity:.15", 40 + k * 3: "opacity:.15", 50 + k * 3: "opacity:1", 100: "opacity:1"})

    # 3. Les 5 scores bruts
    lo, hi = min(float(logits.min()), 0.0), max(float(logits.max()), 0.0)
    span = (hi - lo) or 1.0
    zero = 100 * (0 - lo) / span
    rows = []
    for c in range(len(classes)):
        v = float(logits[c])
        left = zero if v >= 0 else zero - 100 * abs(v) / span
        col = "#8fbf74" if v >= 0 else "#c4b5fd"
        origin = "left" if v >= 0 else "right"
        num = f"{v:+.2f}".replace("-", "−")
        rows.append(f'<span class="fr">{emojis[c]} {classes[c]}</span><div class="track">'
                    f'<div class="bar sc{c}" style="left:{left:.1f}%;width:{100 * abs(v) / span:.1f}%;background:{col};'
                    f'transform-origin:{origin}"></div>'
                    f'<span class="zl" style="left:{zero:.1f}%"></span></div><span class="num">{num}</span>')
    s = a.scene("5 scores", (
        f'<div class="sm">{"".join(rows)}</div>'
        + _caption("Dernière couche : un score par fruit",
                   "La dernière couche n'a que <strong>5 neurones</strong>, un par fruit. Chacun donne un "
                   "<strong>score</strong> : plus il est grand, plus le réseau pense à ce fruit. Ces scores "
                   "peuvent être négatifs et ne sont pas encore des pourcentages.")))
    for c in range(len(classes)):
        a.animate(s, f".sc{c}", {0: "transform:scaleX(0)", 10 + c * 8: "transform:scaleX(0)",
                                 30 + c * 8: "transform:scaleX(1)", 100: "transform:scaleX(1)"})

    # 4. Softmax : scores -> pourcentages
    rows = []
    for c in range(len(classes)):
        p = float(probs[c]) * 100
        rows.append(f'<span class="fr">{emojis[c]} {classes[c]}</span><div class="track">'
                    f'<div class="bar pb{c}" style="left:0;width:{max(p, 0.4):.1f}%;background:'
                    f'{"#a16207" if c == int(np.argmax(probs)) else "#8fbf74"}"></div></div>'
                    f'<span class="num">{p:.1f} %</span>')
    s = a.scene("Softmax", (
        f'<div class="sm">{"".join(rows)}</div>'
        + _caption("Softmax : des scores aux pourcentages",
                   "Softmax calcule <strong>e<sup>score</sup></strong> pour chaque fruit, puis divise par la somme : "
                   "on obtient des pourcentages qui font <strong>100 % au total</strong>. Un petit écart de score "
                   "devient un grand écart de pourcentage.")))
    for c in range(len(classes)):
        a.animate(s, f".pb{c}", {0: "transform:scaleX(0);transform-origin:left", 15: "transform:scaleX(0);transform-origin:left",
                                 55: "transform:scaleX(1);transform-origin:left", 100: "transform:scaleX(1);transform-origin:left"})

    # 5. Décision
    best = int(np.argmax(probs))
    second = int(np.argsort(probs)[::-1][1])
    s = a.scene("Décision", (
        f'<div class="row"><div class="win wn"><span class="em">{emojis[best]}</span>'
        f'<span class="nm">{classes[best]}</span><span class="pc">{probs[best] * 100:.1f} %</span></div></div>'
        + _caption("La décision du réseau",
                   f"Le fruit au plus fort pourcentage l'emporte : <strong>{classes[best]}</strong>. "
                   f"Deuxième choix : {classes[second]} ({probs[second] * 100:.1f} %). Attention : un pourcentage "
                   "élevé veut dire que le réseau est <strong>sûr de lui</strong>, pas qu'il a forcément raison !")))
    a.animate(s, ".wn", {0: "opacity:0;transform:scale(.7)", 15: "opacity:0;transform:scale(.7)",
                         35: "opacity:1;transform:scale(1.06)", 45: "opacity:1;transform:none", 100: "opacity:1;transform:none"})
    html = a.render()
    return html.replace("<style>", "<style>" + CLS_CSS.replace(".cv", f"#{a.id}"), 1)


# ----------------------------------------------------------------------------
# Architecture complète : tout le parcours de l'image
# ----------------------------------------------------------------------------

ARCH_LAYERS = ["max_pooling2d", "max_pooling2d_1", "max_pooling2d_2", "dropout_3",
               "global_average_pooling2d", "dense", "dense_1", "dense_2"]

ARCH_CSS = """
.cv .shared{width:100%}
.cv .arch{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:12px;align-items:stretch;
  max-width:1000px;margin:4px auto 6px}
.cv .ac{position:relative;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;gap:5px;
  padding:8px 3px 7px;border-radius:12px;background:#fff;border:1px solid #dfe9d6;min-width:0}
.cv .ac:not(:last-child):after{content:"";position:absolute;right:-11px;top:50%;border-left:8px solid var(--g2);
  border-top:5px solid transparent;border-bottom:5px solid transparent}
.cv .ac .no{position:absolute;left:5px;top:4px;font:700 10px/1 sans-serif;color:var(--mute)!important}
.cv .ac .vis{height:84px;display:flex;align-items:center;justify-content:center;width:100%}
.cv .ac .nm{font-size:12.5px;font-weight:700;color:var(--g)!important;text-align:center;line-height:1.15}
.cv .ac .dm{font:600 10.5px/1.2 "Source Code Pro",monospace;color:var(--mute)!important;text-align:center}
.cv .ac .stack{--tile:var(--t)}
.cv .ac .op2{font-size:9.5px;line-height:1;padding:2px 5px;border-radius:999px;background:#eef4e8;
  color:var(--g)!important;white-space:nowrap}
.cv .mnet{position:relative;width:100%;max-width:90px;height:84px}
.cv .mnet img{position:absolute;inset:0;width:100%;height:100%;display:block}
.cv .mnet i{position:absolute;width:var(--d);height:var(--d);border-radius:50%;border:1px solid #fff;
  transform:translate(-50%,-50%);box-sizing:border-box}
.cv .mnet span{position:absolute;transform:translate(-50%,-50%);font-size:13px;line-height:1}
.cv .gapv{display:flex;flex-direction:column;align-items:center;gap:4px}
.cv .gr{display:flex;align-items:center;gap:3px}
.cv .gr img{width:20px;height:20px;border-radius:3px;image-rendering:pixelated;display:block}
.cv .gr .ga{width:16px;height:2px;background:var(--g2);position:relative}
.cv .gr .ga:after{content:"";position:absolute;right:-1px;top:-3px;border-left:5px solid var(--g2);
  border-top:4px solid transparent;border-bottom:4px solid transparent}
.cv .gr b{width:10px;height:10px;border-radius:50%;border:1px solid #fff;box-shadow:0 0 0 1px #cbd5c0}
.cv .gm{font:600 9.5px/1 "Source Code Pro",monospace;color:var(--mute)!important}
.cv .sumg{display:grid;grid-template-columns:auto repeat(5,minmax(0,1fr));gap:5px 8px;align-items:end;
  width:100%;max-width:560px;font-size:12px}
.cv .sumg .h{font-weight:700;color:var(--g)!important;align-self:center;white-space:nowrap}
.cv .sumg .c{display:flex;flex-direction:column;align-items:center;gap:2px}
.cv .sumg .c i{display:block;width:70%;border-radius:4px 4px 0 0}
.cv .sumg .c em{font:600 11px "Source Code Pro",monospace;font-style:normal;color:#374151!important}
.cv .sumg .lb{text-align:center;color:var(--mute)!important;font-size:11px}
@media (max-width:760px){.cv .arch{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
  .cv .ac:after{display:none}.cv .ac .vis{height:76px}}
"""


def _stage_params(model):
    """Paramètres réels de chaque étape (blocs, moyenne, couches denses, sortie)."""
    after = {"dropout": 2, "dropout_1": 3, "dropout_2": 4, "dropout_3": 5,
             "global_average_pooling2d": 6, "dropout_4": 7, "dropout_5": 8}
    out, stage = [0] * 9, 1
    for layer in model.layers:
        out[stage] += layer.count_params()
        stage = after.get(layer.name, stage)
    return out


def _svg_src(body, w, h):
    # 'none' : le dessin suit exactement la boîte de l'image, quelle que soit la largeur de la carte
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' "
           f"preserveAspectRatio='none'>{body}</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def _node_ys(n, h=84, pad=8):
    return [pad + i * (h - 2 * pad) / max(n - 1, 1) for i in range(n)]


def _mini_net(left, right, W, right_d=None, right_fill=None, xr=63, labels=None):
    """Petit réseau dense : vrais poids entre quelques neurones de deux couches.

    Les traits sont une image SVG étirée à la taille de la carte ; les neurones sont des
    pastilles HTML placées en %, pour rester bien ronds quelle que soit la largeur.
    """
    w_, h_ = 70, 84
    yl, yr = _node_ys(len(left)), _node_ys(len(right))
    lim = float(np.abs(W).max()) or 1.0
    lines = []
    for i in range(len(left)):
        for j in range(len(right)):
            wv = float(W[i, j])
            lines.append(f"<line x1='7' y1='{yl[i]:.1f}' x2='{xr}' y2='{yr[j]:.1f}' "
                         f"stroke='{'#22c55e' if wv >= 0 else '#c026d3'}' stroke-width='.8' "
                         f"vector-effect='non-scaling-stroke' "
                         f"stroke-opacity='{0.06 + 0.6 * min(1.0, abs(wv) / lim):.2f}'/>")

    def dots(vals, x, ys, diam=None, fills=None):
        lo, hi = float(min(vals.min(), 0)), float(vals.max()) or 1.0
        return "".join(
            f'<i style="left:{100 * x / w_:.1f}%;top:{100 * y / h_:.1f}%;'
            f'--d:{(diam[k] if diam else 8):.0f}px;'
            f'background:{fills[k] if fills else _viridis_css(v, lo, hi)[0]}"></i>'
            for k, (v, y) in enumerate(zip(vals, ys)))

    tags = "".join(f'<span style="left:{100 * (xr + 11) / w_:.0f}%;top:{100 * y / h_:.1f}%">{t}</span>'
                   for t, y in zip(labels or [], yr))
    return (f'<div class="mnet"><img src="{_svg_src("".join(lines), w_, h_)}" alt="">'
            f'{dots(left, 7, yl)}{dots(right, xr, yr, right_d, right_fill)}{tags}</div>')


def _gap_vis(fmaps, gap, channels):
    """Moyenne globale : quelques vraies cartes 7×7, chacune réduite à un point (sa moyenne)."""
    lo, hi = float(min(gap.min(), 0)), float(gap.max()) or 1.0
    rows = "".join(
        f'<span class="gr"><img src="{feature_map_to_png(fmaps[..., c])}" alt="">'
        f'<i class="ga"></i><b style="background:{_viridis_css(gap[c], lo, hi)[0]}"></b></span>'
        for c in channels)
    return f'<div class="gapv">{rows}<span class="gm">⋮ ×256</span></div>'


def render_architecture(model, image_array, acts, classes, emojis):
    """Schéma animé de tout le réseau, construit avec les vrais tenseurs de l'image."""
    rgb_src, _ = _rgb_channels(image_array)
    params = _stage_params(model)
    probs = acts["dense_2"]
    best = int(np.argmax(probs))
    a = Anim(step_seconds=5.0)

    # --- Le schéma fixe : 9 étapes ---
    conv = [("Bloc 1", "max_pooling2d", 3), ("Bloc 2", "max_pooling2d_1", 4),
            ("Bloc 3", "max_pooling2d_2", 5), ("Bloc 4", "dropout_3", 6)]
    cards = [("Entrée", "100×100×3", "RVB",
              f'<div class="stack" style="--n:0;--t:62px"><img class="lay" style="--i:0" src="{rgb_src}" alt=""></div>')]
    sizes = []
    for name, layer, k in conv:
        act = acts[layer]
        h, c = act.shape[0], act.shape[-1]
        t = round(24 + 38 * np.sqrt(h / 100))
        srcs = [feature_map_to_png(act[..., ch]) for ch in most_active_channels(act, k)]
        cards.append((name, f"{h}×{h}×{c}", "conv + pool" if layer != "dropout_3" else "conv", _stack(srcs, off=4).replace('class="stack" style="',
                                                                         f'class="stack" style="--t:{t}px;')))
        sizes.append((h, c))
    # Têtes du réseau : un même petit réseau dessiné sur les cartes 6 à 9, avec les vrais poids
    gap, d1, d2 = acts["global_average_pooling2d"], acts["dense"], acts["dense_1"]
    W1 = model.get_layer("dense").get_weights()[0]
    W2 = model.get_layer("dense_1").get_weights()[0]
    W3 = model.get_layer("dense_2").get_weights()[0]
    shown = list(np.argsort(gap)[::-1][:3])                       # les 3 cartes les plus fortes
    gi = sorted(set(shown) | set(_sample(gap, 8)))[:8]
    i1, i2 = _sample(d1, 8), _sample(d2, 8)
    cards.append(("Moyenne", "256", "moyenne",
                  _gap_vis(acts["dropout_3"], gap, shown)))
    cards.append(("Dense", "512", "ReLU", _mini_net(gap[gi], d1[i1], W1[np.ix_(gi, i1)])))
    cards.append(("Dense", "256", "ReLU", _mini_net(d1[i1], d2[i2], W2[np.ix_(i1, i2)])))
    fills = ["#a16207" if c == best else "#8fbf74" for c in range(len(classes))]
    diam = [5 + 9 * float(probs[c]) for c in range(len(classes))]
    cards.append(("Sortie", "5", "softmax",
                  _mini_net(d2[i2], probs, W3[i2, :], diam, fills, xr=46, labels=emojis)))
    a.shared = '<div class="arch">' + "".join(
        f'<div class="ac a{i}"><span class="no">{i + 1}</span><div class="vis">{vis}</div>'
        f'<span class="nm">{nm}</span><span class="dm">{dm}</span><span class="op2">{op}</span></div>'
        for i, (nm, dm, op, vis) in enumerate(cards)) + "</div>"

    fmt = lambda n: f"{n:,}".replace(",", " ")
    total = sum(params)

    # --- Les étapes ---
    a.scene("Vue d'ensemble", _caption(
        "Tout le parcours de votre image",
        "Votre photo traverse <strong>9 étapes</strong>, de gauche à droite. Chaque vignette est le "
        "<strong>vrai</strong> résultat calculé sur votre image à cette étape."))
    a.scene("Entrée", _caption(
        "1 · L'entrée : 100×100×3",
        "La photo est réduite à 100×100 pixels et séparée en 3 canaux (rouge, vert, bleu) : "
        "<strong>30 000 nombres</strong> au départ."))
    dims = " → ".join(f"{h}×{h}" for h, _ in sizes)
    deps = " → ".join(str(c) for _, c in sizes)
    a.scene("4 blocs", _caption(
        "2 à 5 · Les 4 blocs convolutionnels",
        f"À chaque bloc, l'image <strong>rétrécit</strong> ({dims}) mais les cartes deviennent "
        f"<strong>plus nombreuses</strong> ({deps}) : on passe des bords et couleurs aux formes, "
        f"puis aux parties de fruit. {fmt(sum(params[1:5]))} paramètres appris."))
    a.scene("Moyenne", _caption(
        "6 · La moyenne globale",
        "Chacune des 256 cartes 7×7 est résumée par <strong>un seul nombre</strong> : sa moyenne "
        "(ici, les 3 cartes les plus fortes de votre image et leur point). Il ne reste plus d'image, "
        "seulement 256 indices. Aucun paramètre à apprendre."))
    a.scene("Dense", _caption(
        "7 et 8 · Les couches denses",
        f"Deux couches de <strong>512 puis 256 neurones</strong> combinent ces indices. Chaque point est un "
        f"neurone (couleur = son activation), chaque trait un vrai poids "
        f"(<strong style='color:#15803d'>vert</strong> = positif, <strong style='color:#a21caf'>violet</strong> "
        f"= négatif) ; on n'en dessine que 8 par couche. C'est la partie la plus lourde : "
        f"{fmt(params[6] + params[7])} paramètres."))
    a.scene("Sortie", _caption(
        "9 · La sortie",
        f"5 neurones, un par fruit, puis softmax : plus le point est gros, plus le pourcentage est élevé. "
        f"Pour votre image : <strong>{emojis[best]} {classes[best]} à {probs[best] * 100:.1f} %</strong>."))

    stages = [("Entrée", 100, 3)] + [(f"Bloc {i + 1}", h, c) for i, (h, c) in enumerate(sizes)]
    bars = lambda key, mx, col: "".join(
        f'<div class="c b{j}"><em>{v}</em><i style="height:{max(3, 34 * v / mx):.0f}px;background:{col}"></i></div>'
        for j, v in enumerate(st[key] for st in stages))
    summary = (
        '<div class="sumg"><span></span>' + "".join(f'<span class="lb">{st[0]}</span>' for st in stages)
        + '<span class="h">Taille (px)</span>' + bars(1, 100, "#8fbf74")
        + '<span class="h">Nb de cartes</span>' + bars(2, 256, "#a16207") + "</div>")
    a.scene("Bilan", summary + _caption(
        "En résumé",
        f"<strong>Plus petit, mais plus profond</strong> : le réseau échange les pixels contre du sens. "
        f"Au total, <strong>{fmt(total)} paramètres</strong> appris pendant l'entraînement pour "
        f"reconnaître 5 fruits."))

    # --- Le surlignage qui parcourt le schéma ---
    rest = "opacity:.38;transform:none;box-shadow:none"
    on = "opacity:1;transform:translateY(-3px);box-shadow:0 0 0 2px #a16207,0 6px 14px rgba(0,0,0,.12)"
    calm = "opacity:1;transform:none;box-shadow:none"
    groups = {1: [0], 2: [1, 2, 3, 4], 3: [5], 4: [6, 7], 5: [8]}
    for i in range(9):
        per = {0: {0: rest, 6 + i * 8: rest, 12 + i * 8: on, 20 + i * 8: calm, 100: calm}, 6: {0: calm, 100: calm}}
        for sc, members in groups.items():
            if i in members:
                j = members.index(i)
                per[sc] = {0: rest, 5 + j * 12: rest, 14 + j * 12: on, 100: on}
        a.animate_shared(f".a{i}", rest, per)
    for i in range(5):
        a.animate(6, f".b{i} i", {0: "transform:scaleY(0)", 8 + i * 6: "transform:scaleY(0)",
                                                    25 + i * 6: "transform:scaleY(1)", 100: "transform:scaleY(1)"})
    html = a.render()
    return html.replace("<style>", "<style>" + (ARCH_CSS + ".cv .sumg .c i{transform-origin:bottom}")
                        .replace(".cv", f"#{a.id}"), 1)



def render_feature_grid(act, columns_min=64):
    """Grille responsive de toutes les cartes réelles d'une couche."""
    tiles = "".join(
        f'<figure style="margin:0;text-align:center"><img src="{feature_map_to_png(act[..., c])}" '
        f'style="width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:5px;display:block" alt="">'
        f'<figcaption style="font-size:11px;color:#6b7280;margin-top:2px">#{c + 1}</figcaption></figure>'
        for c in range(act.shape[-1]))
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax({columns_min}px,1fr));'
            f'gap:8px">{tiles}</div>')
