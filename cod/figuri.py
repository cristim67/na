"""Generează figurile și tabelele articolului în ../lucrare/generat/ din rezultate/.

Utilizare: python figuri.py            (toate; rulările lipsă sunt anunțate și omise)
           python figuri.py --latenta  (remăsoară latența; calculatorul trebuie să fie liber)
           python figuri.py --duplicate  (numără imaginile identice între seturi și se oprește)
"""
import json
import sys
import time

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

from experimente import (AICI, AVANSATE, CLASE, CONFIG, FRACTII, REZ, TOATE, augmentare, date,
                         metrici, trasaturi_hog)

GEN = AICI.parent / "lucrare" / "generat"
LATENTA = REZ / "latenta.json"
ROTITE = REZ / "rotite.json"
CULORI = ["#257de0", "#f47230", "#00b894"]
GRI = "#666666"
NUME = {"hog_svm": "HOG + SVM", "mnv2_inghetat": "MobileNetV2 înghețată", "mnv2_ajustat": "MobileNetV2 ajustată",
        "abl_fara_augmentare": "fără augmentare", "abl_fara_bn": "fără normalizare pe lot",
        "abl_dropout": "cu dropout 0,3", "abl_separabil": "convoluții separabile",
        "cnn_w16_b3": "simplă, $28\\times28$", "se28_w16_b3": "SE, $28\\times28$",
        "cnn64_w16_b4": "simplă, $64\\times64$", "se64_w16_b4": "SE, $64\\times64$"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRI, "xtick.color": GRI, "ytick.color": GRI, "axes.axisbelow": True,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .5, "savefig.bbox": "tight"})


def ro(x, z=2):
    return f"{x:.{z}f}".replace(".", ",")


def rulari(nume):
    return [json.loads(f.read_text()) for f in sorted(REZ.glob(f"{nume}_s[0-9].json"))]


def valori(nume, camp="acc", set_="test"):
    return np.array([100 * r[set_][camp] for r in rulari(nume)])


def ms(v):
    """Media ± abaterea standard de selecție, în procente."""
    return f"${ro(v.mean())}" + (f"\\pm{ro(v.std(ddof=1))}$" if len(v) > 1 else "$")


def scrie(nume, randuri):
    (GEN / f"{nume}.tex").write_text("\n".join(" & ".join(map(str, r)) + r"\\" for r in randuri) + "\n")


def salveaza(fig, nume):
    for a in fig.axes:  # virgulă zecimală pe axele cu valori fracționare
        if a.yaxis.get_major_formatter().__class__.__name__ == "ScalarFormatter":
            a.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig.savefig(GEN / f"{nume}.pdf")
    plt.close(fig)


def masoara_latenta():
    """Latența mediană (ms) pentru o imagine, pe CPU, după încălzire."""
    d28, r = date(), {}
    x = d28["test"][0][:1]
    for f in sorted(REZ.glob("*.keras")):
        m = keras.models.load_model(f)
        g = tf.function(lambda a, m=m: m(a, training=False))
        i = tf.constant(np.resize(x, (1, *m.input_shape[1:])).astype("float32"))
        r[f.stem] = mediana(lambda: g(i).numpy())
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C = rulari("hog_svm")[0]["C"]
    svm = make_pipeline(StandardScaler(), SVC(C=C)).fit(trasaturi_hog(d28["train"][0]), d28["train"][1])
    r["hog_svm"] = mediana(lambda: svm.predict(trasaturi_hog(x)))
    LATENTA.write_text(json.dumps(r, indent=1))


def masoara_rotite():
    """Acuratețea pe test cu imaginile originale și cu imagini rotite aleator (interpolate), sămânța 0."""
    r = {}
    for n in ("abl_fara_augmentare", "cnn_w32_b3", *AVANSATE):
        keras.utils.set_random_seed(0)
        x, y = date(CONFIG[n].get("px", 28))["test"]
        m = keras.models.load_model(REZ / f"{n}.keras")
        rotite = tf.constant(x.astype("float32"))
        for strat in augmentare():
            rotite = strat(rotite, training=True)
        r[n] = [100 * float((m.predict(v, batch_size=256, verbose=0).argmax(1) == y).mean())
                for v in (x, rotite.numpy())]
    ROTITE.write_text(json.dumps(r, indent=1))


def duplicate():
    """Imagini identice pixel cu pixel între seturi (secțiunea „Baza de date” din articol)."""
    d = date()
    for a, b in (("test", "train"), ("val", "train"), ("test", "val")):
        e = {x.tobytes(): k for x, k in zip(*d[b])}
        com = [k != e[x.tobytes()] for x, k in zip(*d[a]) if x.tobytes() in e]
        print(f"{a} în {b}: {len(com)} imagini identice, {sum(com)} cu altă etichetă")


def mediana(f, n=200):
    for _ in range(20):
        f()
    t = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return 1000 * float(np.median(t))


def fig_date(d):
    y = {s: np.bincount(d[s][1], minlength=8) for s in d}
    rand = [[c.capitalize(), *(y[s][k] for s in d), sum(y[s][k] for s in d)] for k, c in enumerate(CLASE)]
    scrie("tabel_date", rand + [["Total", *(y[s].sum() for s in d), sum(v.sum() for v in y.values())]])
    x, e = d["train"]
    fig, ax = plt.subplots(2, 4, figsize=(3.5, 2))
    for k, a in enumerate(ax.flat):
        a.imshow(x[np.flatnonzero(e == k)[0]])
        a.set_title(CLASE[k], fontsize=7, pad=2)
        a.axis("off")
    salveaza(fig, "exemple")
    keras.utils.set_random_seed(0)
    img = x[np.flatnonzero(e == 6)[0]]
    lot = tf.constant(np.repeat(img[None], 5, 0).astype("float32"))
    for strat in augmentare():
        lot = strat(lot, training=True)
    fig, ax = plt.subplots(1, 6, figsize=(3.5, .8))
    for k, (a, i) in enumerate(zip(ax, [img, *lot.numpy()])):
        a.imshow(np.clip(i, 0, 255).astype("uint8"))
        a.set_title("original" if k == 0 else "", fontsize=7, pad=2)
        a.axis("off")
    salveaza(fig, "augmentare")


def tabele(lat, y):
    def cost(n):
        r = rulari(n)[0]
        return [ro(r["parametri"] / 1e3, 1), ro(r["macs"] / 1e6, 1)] if "macs" in r else ["--", "--"]

    def rand(eticheta, n):
        return [eticheta, ms(valori(n, set_="val")), ms(valori(n)), ms(valori(n, "f1")), *cost(n),
                ro(lat[n]) if n in lat else "--"]
    are = lambda ns: [n for n in ns if rulari(n)]
    grila = are([n for n in CONFIG if n.startswith("cnn_w")])
    scrie("tabel_grila", [rand(f"$w={CONFIG[n]['w']}$, $B={CONFIG[n]['b']}$", n) for n in grila])
    scrie("tabel_repere", [rand(NUME[n], n) for n in are(["hog_svm", "mnv2_inghetat", "mnv2_ajustat"])])
    scrie("tabel_ablatie", [[e, ms(valori(n, set_="val")), ms(valori(n)), *cost(n)] for n, e in
                            [("cnn_w32_b3", "referință"), *((n, NUME[n]) for n in CONFIG if n.startswith("abl"))]
                            if rulari(n)])
    ext = []
    for n in are(["cnn_w16_b3", *AVANSATE]):
        r = rulari(n)
        tta = ans = "--"
        if n in AVANSATE:
            tta = ms(np.array([100 * k["test_tta"]["acc"] for k in r]))
            p = np.mean([np.load(REZ / f"{n}_s{k['samanta']}_test_tta.npy") for k in r], 0)
            ans = ro(100 * metrici(y, p)["acc"])
        ext.append([NUME[n], ms(valori(n, set_="val")), ms(valori(n)), tta, ans, *cost(n),
                    ro(lat[n]) if n in lat else "--"])
    scrie("tabel_extensii", ext)


def fig_cost():
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    for b, c, m in ((2, CULORI[0], "o"), (3, CULORI[1], "s")):
        ns = [n for n in CONFIG if n.startswith("cnn_w") and n.endswith(f"b{b}") and rulari(n)]
        if ns:
            v = [valori(n) for n in ns]
            ax.errorbar([rulari(n)[0]["macs"] / 1e6 for n in ns], [k.mean() for k in v],
                        [k.std(ddof=1) if len(k) > 1 else 0 for k in v],
                        color=c, marker=m, ms=5, lw=1.5, capsize=2, label=f"CNN, $B={b}$")
    if rulari("mnv2_ajustat"):
        v = valori("mnv2_ajustat")
        ax.errorbar(rulari("mnv2_ajustat")[0]["macs"] / 1e6, v.mean(), v.std(ddof=1) if len(v) > 1 else 0,
                    color=CULORI[2], marker="D", ms=5, ls="", capsize=2, label="MobileNetV2 ajustată")
    ax.set(xscale="log", xlabel="Milioane de operații MAC pe imagine", ylabel="Acuratețe pe test (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    salveaza(fig, "cost")


def fig_date_putine():
    ns = [n for n in [*FRACTII, "cnn_w32_b3"] if rulari(n)]
    if len(ns) < 2:
        return
    fig, ax = plt.subplots(figsize=(3.5, 1.5))
    v = [valori(n) for n in ns]
    ax.errorbar([100 * FRACTII.get(n, {}).get("frac", 1) for n in ns], [k.mean() for k in v],
                [k.std(ddof=1) if len(k) > 1 else 0 for k in v], color=CULORI[0], marker="o", ms=5, lw=1.5, capsize=2)
    ax.set(xlabel="Procent din setul de antrenare", ylabel="Acuratețe pe test (%)", xticks=[10, 25, 50, 100])
    salveaza(fig, "date_putine")


def fig_model(n, y):
    """Curbele de antrenare, matricea de confuzie, Grad-CAM și t-SNE pentru sămânța 0 a modelului ales."""
    h = rulari(n)[0]["istoric"]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7), layout="constrained")
    for a, k, t in zip(ax, ("loss", "accuracy"), ("Entropie încrucișată", "Acuratețe")):
        for s, c, e in (("", CULORI[0], "antrenare"), ("val_", CULORI[1], "validare")):
            a.plot(range(1, len(h[k]) + 1), h[s + k], color=c, lw=1.2, label=e)
        a.set_title(t, fontsize=8)
        a.set_xlabel("Epoca")
    ax[0].legend(frameon=False, fontsize=7)
    salveaza(fig, "curbe")

    pred = np.load(REZ / f"{n}_s0.npy").argmax(1)
    c = confusion_matrix(y, pred)
    p = 100 * c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.imshow(p, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, j in np.argwhere(c > 0):
        ax.text(j, i, c[i, j], ha="center", va="center", fontsize=7, color="white" if p[i, j] > 55 else "#191919")
    ax.set_xticks(range(8), CLASE, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(8), CLASE, fontsize=7)
    ax.set(xlabel="Clasa prezisă", ylabel="Clasa reală")
    ax.grid(False)
    salveaza(fig, "confuzie")

    x = date(CONFIG[n].get("px", 28))["test"][0]
    m = keras.models.load_model(REZ / f"{n}.keras")
    gap = next(s for s in m.layers[::-1] if isinstance(s, keras.layers.GlobalAveragePooling2D))
    # Harta dinaintea ultimului MaxPool are rezoluție dublă față de intrarea în medierea globală.
    pool = next(s for s in m.layers[::-1] if isinstance(s, keras.layers.MaxPooling2D))
    g = keras.Model(m.input, [pool.input, m.output])
    fig, ax = plt.subplots(2, 8, figsize=(3.5, 1.05), gridspec_kw=dict(hspace=.04, wspace=.06))
    for k in range(8):
        i = np.flatnonzero((y == k) & (pred == k))[0]
        with tf.GradientTape() as t:
            harta, iesire = g(x[i:i + 1].astype("float32"), training=False)
            scor = tf.math.log(iesire[0, k] + 1e-7)
        w = tf.reduce_mean(t.gradient(scor, harta), (1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(w * harta, -1, keepdims=True))
        cam = tf.image.resize(cam, x.shape[1:3])[0, ..., 0].numpy()
        for a in ax[:, k]:
            a.imshow(x[i])
            a.axis("off")
        ax[1, k].imshow(cam / (cam.max() + 1e-9), cmap="inferno", alpha=.5)
        ax[0, k].set_title(CLASE[k].replace(" ", "\n"), fontsize=5.5, pad=2)
    salveaza(fig, "gradcam")

    f = keras.Model(m.input, gap.output).predict(x, batch_size=256, verbose=0)
    z = TSNE(random_state=0).fit_transform(f)
    fig, ax = plt.subplots(2, 4, figsize=(3.5, 2.1), layout="constrained")
    for k, a in enumerate(ax.flat):  # câte un panou pe clasă: opt culori suprapuse nu se disting
        a.scatter(*z.T, s=.5, color="#dcdcdc", linewidths=0, rasterized=True)
        a.scatter(*z[y == k].T, s=1.5, color=CULORI[0], linewidths=0, rasterized=True)
        a.set_title(CLASE[k], fontsize=7, pad=2)
        a.set(xticks=[], yticks=[])
    fig.savefig(GEN / "tsne.pdf", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    if "--duplicate" in sys.argv:
        sys.exit(duplicate())
    GEN.mkdir(exist_ok=True)
    lipsa = [f"{n}_s{s}" for n in TOATE for s in ((0,) if n == "hog_svm" else (0, 1, 2))
             if not (REZ / f"{n}_s{s}.json").exists()]
    if lipsa:
        print(f"ATENȚIE: lipsesc {len(lipsa)} rulări; tabelele sunt parțiale:", *lipsa)
    if "--latenta" in sys.argv:
        masoara_latenta()
    if not ROTITE.exists():
        masoara_rotite()
    etichete = {"abl_fara_augmentare": "$w=32$, $B=3$, fără augmentare", "cnn_w32_b3": "$w=32$, $B=3$"}
    scrie("tabel_rotite", [[etichete.get(n, NUME.get(n)), *map(ro, v)]
                           for n, v in json.loads(ROTITE.read_text()).items()])
    d = date()
    y = d["test"][1]
    fig_date(d)
    tabele(json.loads(LATENTA.read_text()) if LATENTA.exists() else {}, y)
    fig_cost()
    fig_date_putine()
    ales = max((n for n in CONFIG if rulari(n)), key=lambda n: valori(n, set_="val").mean())
    print("Model ales pe validare:", ales)
    fig_model(ales, y)
