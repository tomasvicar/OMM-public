"""TPE (tree-structured Parzen estimator) od nuly — celá metoda na jednu obrazovku.

Hledáme dávku, interval a navíc **způsob podání** (tableta, bolus, infuze).
To je kategorie: nemá vzdálenost, takže gaussovský proces by si s ní neporadil.
TPE vzdálenost nepotřebuje. V každém kroku:

1. rozdělí pokusy na **dobré** (nejlepší čtvrtina) a **špatné**;
2. nad každou skupinou postaví hustotu nastavení: `l` pro dobré, `g` pro špatné
   (číslo: hrbolek na každý pokus; kategorie: histogram);
3. nalosuje kandidáty z `l` a vezme toho s největším poměrem `l / g`;
4. změří ho a přidá mezi pokusy.

    cd prednasky/L10/kod && uv run python tpe_od_nuly.py
"""

import numpy as np

from spolecne import skore            # simulátor pacienta (bez šumu)

CISLA = {"davka": (20.0, 100.0), "interval": (10.0, 35.0)}     # číslo má meze
PODANI = ["tableta", "bolus", "infuze"]                        # kategorie má výčet
BONUS = {"tableta": -8.0, "bolus": 0.0, "infuze": 6.0}         # body za způsob podání
OPTIMUM = 48.13       # infuze, 60 mg/m², 21 dní

GAMA = 0.25           # podíl pokusů, kterým říkáme „dobré“
SIRKA = 0.10          # šířka hrbolku jako zlomek rozsahu proměnné
KANDIDATU = 24        # kolik kandidátů se v jednom kroku losuje z l
START, KROKU = 4, 12  # náhodné starty a kroky TPE: dohromady 16 vyhodnocení


def skutecne_skore(x):
    return float(skore(x["davka"], x["interval"])) + BONUS[x["podani"]]


def zmer(x, rng):
    """Jedno drahé vyhodnocení: skutečné skóre plus šum."""
    return skutecne_skore(x) + rng.normal(0, 2.0)


def hustota_cisla(pokusy, body, meze, sirka=SIRKA):
    """Hustota čísla: hrbolek na každém pokusu plus jeden pomyslný pokus
    rozprostřený přes celý rozsah (aby hustota nikde nebyla nula)."""
    rozsah = meze[1] - meze[0]
    h = sirka * rozsah
    odstup = (np.asarray(body)[:, None] - np.asarray(pokusy)[None, :]) / h
    hrbolky = np.exp(-0.5 * odstup**2) / (h * np.sqrt(2 * np.pi))
    return (hrbolky.sum(axis=1) + 1 / rozsah) / (len(pokusy) + 1)


def hustota_podani(pokusy):
    """Hustota kategorie: histogram plus pomyslný pokus rozdělený na třetiny."""
    pocty = np.array([pokusy.count(p) for p in PODANI])
    return (pocty + 1 / 3) / (len(pokusy) + 1)


def kandidati_z_l(dobre, meze, rng):
    """Nalosuje kandidáty z hustoty dobrých pokusů: vyber dobrý pokus a přičti
    kousek šumu; občas místo toho sáhni kamkoli (pomyslný pokus)."""
    k = len(dobre)
    ktery = rng.integers(0, k + 1, size=KANDIDATU)          # k = pomyslný pokus
    kolem_dobrych = np.asarray(dobre)[np.minimum(ktery, k - 1)] \
        + rng.normal(0, SIRKA * (meze[1] - meze[0]), size=KANDIDATU)
    kdekoli = rng.uniform(*meze, size=KANDIDATU)
    return np.clip(np.where(ktery < k, kolem_dobrych, kdekoli), *meze)


def navrhni(pokusy, hodnoty, rng):
    """Další pokus: kandidát z l s největším poměrem l / g."""
    # 1) rozděl: nejlepší čtvrtina jsou dobré pokusy, zbytek špatné
    poradi = np.argsort(-np.array(hodnoty))
    k = int(np.ceil(GAMA * len(pokusy)))
    dobre = [pokusy[i] for i in poradi[:k]]
    spatne = [pokusy[i] for i in poradi[k:]]

    # 2) a 3) každá proměnná zvlášť; poměry se mezi proměnnými násobí
    kandidati, pomer = {}, np.ones(KANDIDATU)
    for jmeno, meze in CISLA.items():
        x_dobre = [p[jmeno] for p in dobre]
        x_spatne = [p[jmeno] for p in spatne]
        x = kandidati_z_l(x_dobre, meze, rng)
        pomer *= hustota_cisla(x_dobre, x, meze) / hustota_cisla(x_spatne, x, meze)
        kandidati[jmeno] = x

    l = hustota_podani([p["podani"] for p in dobre])
    g = hustota_podani([p["podani"] for p in spatne])
    volba = rng.choice(3, size=KANDIDATU, p=l)               # kategorie: losuj z histogramu
    pomer *= l[volba] / g[volba]
    kandidati["podani"] = [PODANI[i] for i in volba]

    nej = np.argmax(pomer)
    return {jmeno: kandidati[jmeno][nej] for jmeno in kandidati}


def nahodny_pokus(rng):
    return {"davka": rng.uniform(*CISLA["davka"]),
            "interval": rng.uniform(*CISLA["interval"]),
            "podani": str(rng.choice(PODANI))}


def tpe(seed):
    """Celá smyčka: 4 náhodné starty a 12 kroků TPE."""
    rng = np.random.default_rng(seed)
    pokusy = [nahodny_pokus(rng) for _ in range(START)]
    hodnoty = [zmer(x, rng) for x in pokusy]
    for _ in range(KROKU):
        x = navrhni(pokusy, hodnoty, rng)
        pokusy.append(x)
        hodnoty.append(zmer(x, rng))            # drahé!
    return pokusy, hodnoty


if __name__ == "__main__":
    # Referenční běh ze slidů. TPE nemá mu, doporučí proto nejlepší změřený pokus.
    pokusy, hodnoty = tpe(seed=7)
    for i, (x, y) in enumerate(zip(pokusy, hodnoty), start=1):
        print(f"{i:3d}  d = {x['davka']:5.1f}  T = {x['interval']:4.1f}  {x['podani']:8s}"
              f"změřeno {y:7.2f}  skutečně {skutecne_skore(x):7.2f}")
    x = pokusy[np.argmax(hodnoty)]
    print(f"doporučení: {x['podani']}, d = {x['davka']:.1f}, T = {x['interval']:.1f}, "
          f"změřeno {max(hodnoty):.2f}, skutečně {skutecne_skore(x):.2f} z {OPTIMUM}")

    # Varovný běh: oba starty s infuzí dopadly špatně a infuze už šanci nedostala.
    pokusy, hodnoty = tpe(seed=4)
    x = pokusy[np.argmax(hodnoty)]
    print(f"\nseed 4: doporučení {x['podani']}, ztráta {OPTIMUM - skutecne_skore(x):.1f} bodu")

    # Síla metody: 40 běhů TPE proti náhodnému hledání se stejným rozpočtem.
    ztrata_tpe, ztrata_nahoda = [], []
    for seed in range(100, 140):
        pokusy, hodnoty = tpe(seed)
        ztrata_tpe.append(OPTIMUM - skutecne_skore(pokusy[np.argmax(hodnoty)]))
        rng = np.random.default_rng(seed)
        pokusy = [nahodny_pokus(rng) for _ in range(START + KROKU)]
        hodnoty = [zmer(x, rng) for x in pokusy]
        ztrata_nahoda.append(OPTIMUM - skutecne_skore(pokusy[np.argmax(hodnoty)]))
    print(f"\nmedián ztráty ze 40 běhů: TPE {np.median(ztrata_tpe):.1f} bodu, "
          f"náhoda {np.median(ztrata_nahoda):.1f} bodu")
    print(f"do 2 bodů od optima: TPE {sum(z <= 2 for z in ztrata_tpe)} běhů, "
          f"náhoda {sum(z <= 2 for z in ztrata_nahoda)} běhů")
