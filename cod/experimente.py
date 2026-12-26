"""Experimente BloodMNIST. Utilizare: python experimente.py <configurație> <sămânță>  (sau --lista)

Fiecare rulare scrie rezultate/<configurație>_s<sămânță>.json și .npy (probabilitățile pe test).
"""
import json
import os
import sys
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers as L
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

AICI = Path(__file__).resolve().parent
REZ = AICI / "rezultate"
URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
MD5 = "7053d0359d879ad8a5505303e11de1dc"
URL64 = "https://zenodo.org/records/10519652/files/bloodmnist_64.npz?download=1"
MD5_64 = "2b94928a2ae4916078ca51e05b6b800b"
CLASE = ["bazofil", "eozinofil", "eritroblast", "granulocit imatur",
         "limfocit", "monocit", "neutrofil", "trombocit"]
LOT = 128
EPOCI = 30

# Referința pentru ablație este cnn_w32_b3; fiecare variantă schimbă un singur factor.
CONFIG = {f"cnn_w{w}_b{b}": dict(w=w, b=b) for w in (8, 16, 32, 64) for b in (2, 3)}
CONFIG |= {
    "abl_fara_augmentare": dict(w=32, b=3, aug=False),
    "abl_fara_bn": dict(w=32, b=3, bn=False),
    "abl_dropout": dict(w=32, b=3, dropout=0.3),
    "abl_separabil": dict(w=32, b=3, separabil=True),
}
# Arhitectură (simplă / reziduală cu atenție SE) x rezoluție (28 / 64); a patra combinație este cnn_w16_b3.
AVANSATE = {
    "se28_w16_b3": dict(w=16, b=3, se=True),
    "cnn64_w16_b4": dict(w=16, b=4, px=64),
    "se64_w16_b4": dict(w=16, b=4, se=True, px=64),
}
FRACTII = {f"date_{int(100 * f)}": dict(w=32, b=3, frac=f) for f in (0.1, 0.25, 0.5)}
CONFIG |= AVANSATE | FRACTII
TOATE = ["hog_svm", "mnv2_inghetat", "mnv2_ajustat", *CONFIG]


def date(px=28):
    cale = (keras.utils.get_file("bloodmnist.npz", URL, file_hash=MD5) if px == 28 else
            keras.utils.get_file("bloodmnist_64.npz", URL64, file_hash=MD5_64))
    d = np.load(cale)
    return {s: (d[f"{s}_images"], d[f"{s}_labels"].ravel().astype("int32"))
            for s in ("train", "val", "test")}


def augmentare():
    # Celulele nu au orientare preferențială, deci rotația completă păstrează eticheta.
    return [L.RandomFlip("horizontal_and_vertical"), L.RandomRotation(0.5, fill_mode="reflect")]


def bloc_se(h, filtre):
    """Bloc rezidual cu recalibrarea canalelor (squeeze-and-excitation, raport 8)."""
    scurt = h if h.shape[-1] == filtre else L.BatchNormalization()(
        L.Conv2D(filtre, 1, use_bias=False)(h))
    h = L.ReLU()(L.BatchNormalization()(L.Conv2D(filtre, 3, padding="same", use_bias=False)(h)))
    h = L.BatchNormalization()(L.Conv2D(filtre, 3, padding="same", use_bias=False)(h))
    a = L.GlobalAveragePooling2D(keepdims=True)(h)
    a = L.Dense(filtre, activation="sigmoid")(L.Dense(filtre // 8, activation="relu")(a))
    return L.ReLU()(L.Add()([scurt, L.Multiply()([h, a])]))


def cnn(w, b, aug=True, bn=True, dropout=0.0, separabil=False, se=False, px=28):
    Conv = L.SeparableConv2D if separabil else L.Conv2D
    intrare = h = L.Input((px, px, 3))
    h = L.Rescaling(1 / 255)(h)
    for strat in augmentare() if aug else []:
        h = strat(h)
    for k in range(b):
        for _ in range(2):
            if se:
                h = bloc_se(h, w * 2**k)
                continue
            h = Conv(w * 2**k, 3, padding="same", use_bias=not bn)(h)
            if bn:
                h = L.BatchNormalization()(h)
            h = L.ReLU()(h)
        h = L.MaxPooling2D()(h)
    h = L.GlobalAveragePooling2D()(h)
    if dropout:
        h = L.Dropout(dropout)(h)
    return keras.Model(intrare, L.Dense(8, activation="softmax")(h))


def mobilenet():
    baza = keras.applications.MobileNetV2(
        input_shape=(96, 96, 3), include_top=False, weights="imagenet", pooling="avg")
    baza.trainable = False
    intrare = h = L.Input((28, 28, 3))
    for strat in augmentare():
        h = strat(h)
    h = L.Resizing(96, 96)(h)
    h = L.Rescaling(1 / 127.5, offset=-1)(h)
    h = baza(h, training=False)  # statisticile BatchNorm rămân cele din ImageNet
    return keras.Model(intrare, L.Dense(8, activation="softmax")(h)), baza


def submultime(x, y, frac):
    """Submulțime stratificată, repetată astfel încât numărul de pași de antrenare să rămână același."""
    rng = np.random.default_rng(keras.random.randint((), 0, 2**31 - 1).numpy())
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:round(frac * (y == c).sum())]
                          for c in range(8)])
    idx = np.resize(idx, len(y))
    return x[idx], y[idx]


def prezice_tta(model, x):
    """Media predicțiilor pe cele 8 simetrii ale pătratului (rotații de 90 de grade și oglindiri)."""
    return np.mean([model.predict(np.rot90(v, k, (1, 2)), batch_size=256, verbose=0)
                    for v in (x, x[:, :, ::-1]) for k in range(4)], axis=0)


def antreneaza(model, d, epoci, lr):
    """Adam cu descreștere cosinus; păstrează ponderile epocii cu acuratețea maximă pe validare."""
    pasi = epoci * int(np.ceil(len(d["train"][0]) / LOT))
    model.compile(keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, pasi)),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    oprire = keras.callbacks.EarlyStopping("val_accuracy", mode="max", patience=epoci,
                                           restore_best_weights=True)
    return model.fit(*d["train"], batch_size=LOT, epochs=epoci, validation_data=d["val"],
                     callbacks=[oprire], verbose=0).history


def trasaturi_hog(x):
    """HOG pe luminanță + histogramă de culoare (16 intervale pe canal)."""
    from skimage.color import rgb2gray
    from skimage.feature import hog
    return np.stack([np.concatenate([
        hog(rgb2gray(i), orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)),
        *(np.histogram(i[..., c], 16, (0, 256))[0] / i[..., c].size for c in range(3)),
    ]) for i in x])


def hog_svm(d):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    X = {s: trasaturi_hog(x) for s, (x, _) in d.items()}
    modele = [make_pipeline(StandardScaler(), SVC(C=C)).fit(X["train"], d["train"][1])
              for C in (1, 10, 100)]
    ales = max(modele, key=lambda m: m.score(X["val"], d["val"][1]))
    # AUC cere scoruri normalizate; softmax peste scorurile OvR păstrează clasa prezisă.
    prob = {s: tf.nn.softmax(ales.decision_function(X[s])).numpy() for s in ("val", "test")}
    return prob, {"C": ales[-1].C, "trasaturi": X["train"].shape[1]}


def macs(model):
    """Înmulțiri-acumulări per imagine (convoluții și straturi dense)."""
    total = 0
    for s in model.layers:
        if isinstance(s, keras.Model):
            total += macs(s)
        elif isinstance(s, L.SeparableConv2D):
            _, H, W, _ = s.output.shape
            total += H * W * (int(np.prod(s.depthwise_kernel.shape)) + int(np.prod(s.pointwise_kernel.shape)))
        elif isinstance(s, (L.Conv2D, L.DepthwiseConv2D)):
            _, H, W, _ = s.output.shape
            total += H * W * int(np.prod(s.kernel.shape))
        elif isinstance(s, L.Dense):
            total += int(np.prod(s.kernel.shape))
    return total


def metrici(y, p):
    pred = p.argmax(1)
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"),
                auc=roc_auc_score(y, p, multi_class="ovr"))


def ruleaza(nume, samanta=0):
    """Rulează o configurație sau întoarce rezultatul deja salvat."""
    fisier = REZ / f"{nume}_s{samanta}.json"
    if fisier.exists():
        return json.loads(fisier.read_text())
    REZ.mkdir(exist_ok=True)
    keras.utils.set_random_seed(samanta)
    cfg = dict(CONFIG.get(nume, {}))
    d = date(cfg.get("px", 28))
    frac = cfg.pop("frac", None)
    if frac:
        d["train"] = submultime(*d["train"], frac)
    r = dict(nume=nume, samanta=samanta)
    t = time.time()
    if nume == "hog_svm":
        prob, extra = hog_svm(d)
        r |= extra
    else:
        if nume.startswith("mnv2"):
            model, baza = mobilenet()
            r["istoric"] = antreneaza(model, d, 5, 1e-3)
            if nume == "mnv2_ajustat":
                baza.trainable = True
                r["istoric"] = antreneaza(model, d, 10, 1e-4)
        else:
            model = cnn(**cfg)
            r["istoric"] = antreneaza(model, d, EPOCI, 1e-3)
        prob = {s: model.predict(d[s][0], batch_size=256, verbose=0) for s in ("val", "test")}
        r |= dict(parametri=model.count_params(), macs=macs(model))
        if nume in AVANSATE:
            for s in ("val", "test"):
                tta = prezice_tta(model, d[s][0])
                r[f"{s}_tta"] = metrici(d[s][1], tta)
                np.save(REZ / f"{nume}_s{samanta}_{s}_tta.npy", tta.astype("float32"))
                np.save(REZ / f"{nume}_s{samanta}_{s}.npy", prob[s].astype("float32"))
        if samanta == 0:
            model.save(REZ / f"{nume}.keras")
    r["durata_s"] = time.time() - t
    for s in ("val", "test"):
        r[s] = metrici(d[s][1], prob[s])
    np.save(REZ / f"{nume}_s{samanta}.npy", prob["test"].astype("float32"))
    fisier.write_text(json.dumps(r))  # ultimul: existența JSON-ului marchează o rulare completă
    return r


if __name__ == "__main__":
    if sys.argv[1] == "--lista":
        print("\n".join(f"{n} {s}" for n in TOATE for s in ((0,) if n == "hog_svm" else (0, 1, 2))))
    else:
        fire = int(os.environ.get("FIRE", 0))
        tf.config.threading.set_intra_op_parallelism_threads(fire)
        r = ruleaza(sys.argv[1], int(sys.argv[2]))
        print(r["nume"], r["samanta"], f"{r['durata_s']:.0f}s", "val", r["val"], "test", r["test"], flush=True)
