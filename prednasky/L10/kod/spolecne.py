"""Společné nastavení, paleta a závazná čísla hlavního příkladu desáté přednášky.

Hlavní průběžný příklad: **hledání dávkovacího režimu chemoterapie**. Hledají
se dvě čísla — dávka na cyklus `d` (mg/m²) a interval mezi cykly `T` (dny) —
a jedno vyhodnocení znamená pustit simulátor pacienta, tedy drahou, zašuměnou
černou skříňku bez derivace.

Simulátor je **hračka, ne farmakologický model**; je z něj vidět jen tvar
kompromisu, ne skutečná léčba. Skóre se skládá z pěti mechanismů:

    S(d, T) = ucinek(I) - akutni(d) - kumulativni(I) - zatez(T) - regrust(T)

kde `I = d/T` je dávková intenzita:

- `ucinek`   — zmenšení nádoru roste s dávkovou intenzitou `I` a saturuje;
- `akutni`   — akutní toxicita jedné dávky s prahem kolem `D0` mg/m²;
- `kumulativni` — toxicita z nedostatečného zotavení, roste s `I` kvadraticky;
- `zatez`    — zátěž pacienta a pracoviště, každá návštěva něco stojí;
- `regrust`  — repopulace nádoru, když je mezi cykly moc velká pauza.

Poslední dva členy svírají interval z obou stran, takže optimum je opravdu
vrchol, ne hřeben — jinak by ho stejně dobře našlo náhodné hledání a hlavní
obrázek přednášky by nedával smysl.

Konstanty `K`, `D0`, `W`, `ALFA`, `RO` a `T_REF` jsou zvolené ručně, `BETA`
a `GAMA` jsou **dopočítané** tak, aby gradient skóre byl přesně nulový v bodě

    (d*, T*) = (60 mg/m², 21 dni),

tedy na kulatém čísle, které navíc odpovídá běžnému třítýdennímu cyklu.
Optimum je `S* = 42,13` bodu. Že vyšlo na kulatém režimu, je důsledek volby
konstant — na slidech je to řečeno nahlas.
"""

import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.special import erf

OUT = Path(__file__).resolve().parents[1] / "obrazky"
OUT.mkdir(exist_ok=True)
plt.rcParams["svg.hashsalt"] = "mpc-omm-l10"
SVG_METADATA = {"Date": None}

# Paleta je společná pro celý předmět (shodná s prvními třemi přednáškami).
MODRA = "#12355b"
TYRKYSOVA = "#007f86"
CERVENA = "#c73e1d"
ORANZOVA = "#e9a23b"
SVETLE_MODRA = "#d9eef7"
SEDIVA = "#eef2f4"

# --- Simulátor pacienta: závazné konstanty ---------------------------------

K = 0.55        # jak rychle saturuje účinek s dávkovou intenzitou
D0 = 85.0       # práh akutní toxicity [mg/m2]
W = 6.0         # šířka prahu [mg/m2]
ALFA = 40.0     # váha akutní toxicity
RO = 0.05       # váha repopulace nádoru při dlouhé pauze
T_REF = 14.0    # od jakého intervalu se repopulace projeví [dny]

DAVKA_OPT = 60.0      # d* [mg/m2]
INTERVAL_OPT = 21.0   # T* [dny]

MEZE = ((20.0, 100.0), (10.0, 35.0))   # (d_min, d_max), (T_min, T_max)
SIGMA_SUM = 2.0                        # smerodatna odchylka odezvy pacienta
SEED = 4


def _dopocitej_konstanty():
    """Vrátí (BETA, GAMA) takové, že gradient skóre v optimu je nulový.

    Ze stacionarity ve dvou proměnných plyne po dosazení `I = d/T`
    a označení `P = 100 K exp(-K I) - 2 BETA I`:

        P / T  = ALFA * sigma'(d)                       (derivace podle davky)
        P * d  = 21 GAMA - 2 RO (T - T_REF) T^2         (derivace podle intervalu)

    První rovnice dá `P`, a tím i `BETA`; druhá pak `GAMA`.
    """
    d, t = DAVKA_OPT, INTERVAL_OPT
    inten = d / t
    sklon_ucinku = 100.0 * K * np.exp(-K * inten)
    sig = 1.0 / (1.0 + np.exp(-(d - D0) / W))
    sig_derivace = sig * (1.0 - sig) / W

    p = t * ALFA * sig_derivace
    beta = (sklon_ucinku - p) / (2.0 * inten)
    gama = (p * d + 2.0 * RO * (t - T_REF) * t**2) / 21.0
    return beta, gama


BETA, GAMA = _dopocitej_konstanty()   # 1,6312 a 20,7136


def skore(davka, interval):
    """Skóre režimu: zmenšení nádoru minus toxicita minus zátěž. Bez šumu."""
    davka = np.asarray(davka, dtype=float)
    interval = np.asarray(interval, dtype=float)
    inten = davka / interval
    ucinek = 100.0 * (1.0 - np.exp(-K * inten))
    akutni = ALFA / (1.0 + np.exp(-(davka - D0) / W))
    kumulativni = BETA * inten**2
    zatez = GAMA * (21.0 / interval)
    regrust = RO * np.maximum(0.0, interval - T_REF) ** 2
    return ucinek - akutni - kumulativni - zatez - regrust


SKORE_OPT = float(skore(DAVKA_OPT, INTERVAL_OPT))   # 42,13


def zmer(davka, interval, rng):
    """Jedno **drahé** vyhodnocení: skóre plus odezva konkrétního pacienta."""
    return skore(davka, interval) + rng.normal(0.0, SIGMA_SUM,
                                               size=np.shape(davka))


# --- Gaussovský proces: patnáct řádků, žádná knihovna ----------------------
#
# Vstupy se před modelováním přeškálují na jednotkovou krychli, protože
# mg/m2 a dny nejsou srovnatelné jednotky a jedna délková škála by musela
# sloužit obojímu.
#
# Délková škála a amplituda jádra nejsou hádané: vyšly z maximalizace
# marginální věrohodnosti na 40 náhodných měřeních (skript ve `zdroje.md`).
# Ve slidech se tomu říká „jádro je samo hyperparametr“.

DELKA_JADRA = 0.38     # v jednotkách přeškálované krychle
AMPLITUDA = 43.0       # smerodatna odchylka apriorniho rozdeleni [body skore]
KAPA_UCB = 2.0         # kompromis pruzkum/vyuziti u akvizice UCB


def na_jednotkovou(body):
    """Přeškáluje body z fyzikálních jednotek na krychli [0, 1]^2."""
    body = np.atleast_2d(np.asarray(body, dtype=float))
    dolni = np.array([MEZE[0][0], MEZE[1][0]])
    horni = np.array([MEZE[0][1], MEZE[1][1]])
    return (body - dolni) / (horni - dolni)


def jadro_rbf(a, b, delka=DELKA_JADRA, amplituda=AMPLITUDA):
    """Gaussovo (RBF) jádro: k(x, x') = A^2 exp(-||x - x'||^2 / (2 l^2))."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return amplituda**2 * np.exp(-0.5 * d2 / delka**2)


def gp_posterior(x_data, y_data, x_dotaz, delka=DELKA_JADRA, amplituda=AMPLITUDA,
                 sum_=SIGMA_SUM, prumer=None):
    """Aposteriorní střední hodnota a směrodatná odchylka gaussovského procesu.

    Vrací dvojici polí `(mu, sigma)` v bodech `x_dotaz`. Vstupy se očekávají
    už přeškálované na jednotkovou krychli.
    """
    x_data = np.atleast_2d(np.asarray(x_data, dtype=float))
    y_data = np.asarray(y_data, dtype=float)
    x_dotaz = np.atleast_2d(np.asarray(x_dotaz, dtype=float))
    prumer = float(y_data.mean()) if prumer is None else float(prumer)

    kk = jadro_rbf(x_data, x_data, delka, amplituda)
    kk = kk + (sum_**2 + 1e-8) * np.eye(len(x_data))
    ks = jadro_rbf(x_data, x_dotaz, delka, amplituda)
    reseni = np.linalg.solve(kk, np.column_stack([y_data - prumer, ks]))
    alfa, v = reseni[:, 0], reseni[:, 1:]

    mu = prumer + ks.T @ alfa
    rozptyl = amplituda**2 - np.einsum("ij,ij->j", ks, v)
    return mu, np.sqrt(np.clip(rozptyl, 1e-12, None))


# --- Akviziční funkce ------------------------------------------------------


def _fi(z):
    """Distribuční funkce normovaného normálního rozdělení."""
    return 0.5 * (1.0 + erf(np.asarray(z) / np.sqrt(2.0)))


def _fi_hustota(z):
    return np.exp(-0.5 * np.asarray(z) ** 2) / np.sqrt(2.0 * np.pi)


def akvizice_pi(mu, sigma, nejlepsi, xi=0.01):
    """Pravděpodobnost zlepšení."""
    z = (mu - nejlepsi - xi) / sigma
    return _fi(z)


def akvizice_ei(mu, sigma, nejlepsi, xi=0.01):
    """Očekávané zlepšení."""
    rozdil = mu - nejlepsi - xi
    z = rozdil / sigma
    return rozdil * _fi(z) + sigma * _fi_hustota(z)


def akvizice_ucb(mu, sigma, nejlepsi=None, kapa=KAPA_UCB):
    """Horní mez spolehlivosti (optimismus tváří v tvář nejistotě)."""
    return mu + kapa * sigma


AKVIZICE = {"PI": akvizice_pi, "EI": akvizice_ei, "UCB": akvizice_ucb}


# --- Celá smyčka bayesovské optimalizace -----------------------------------


def mrizka_kandidatu(n=61):
    """Pravidelná mřížka kandidátních bodů ve fyzikálních jednotkách."""
    d = np.linspace(*MEZE[0], n)
    t = np.linspace(*MEZE[1], n)
    dd, tt = np.meshgrid(d, t, indexing="ij")
    return d, t, np.column_stack([dd.ravel(), tt.ravel()])


def bayesovska_optimalizace(pocet_kroku=8, pocet_start=4, akvizice="EI",
                            kapa=KAPA_UCB, seed=SEED, delka=DELKA_JADRA,
                            amplituda=AMPLITUDA):
    """Spustí bayesovskou optimalizaci nad simulátorem pacienta.

    Vrací slovník s historií: navštívené body, naměřená skóre a v každém kroku
    i model (mu, sigma) a akvizici na mřížce, aby z toho šla udělat animace.
    """
    rng = np.random.default_rng(seed)
    _, _, kandidati = mrizka_kandidatu()

    # Náhodný start (Latin-hypercube-like: rovnoměrně v obou souřadnicích).
    body = np.column_stack([
        rng.permutation(np.linspace(*MEZE[0], pocet_start + 2)[1:-1]),
        rng.permutation(np.linspace(*MEZE[1], pocet_start + 2)[1:-1]),
    ])
    hodnoty = zmer(body[:, 0], body[:, 1], rng)

    historie = {"body": [body.copy()], "hodnoty": [hodnoty.copy()],
                "mu": [], "sigma": [], "akvizice": [], "vybrany": []}
    fun = AKVIZICE[akvizice]

    for _ in range(pocet_kroku):
        mu, sigma = gp_posterior(na_jednotkovou(body), hodnoty,
                                 na_jednotkovou(kandidati), delka, amplituda)
        if akvizice == "UCB":
            a = fun(mu, sigma, kapa=kapa)
        else:
            a = fun(mu, sigma, hodnoty.max())
        novy = kandidati[int(np.argmax(a))]

        historie["mu"].append(mu)
        historie["sigma"].append(sigma)
        historie["akvizice"].append(a)
        historie["vybrany"].append(novy.copy())

        body = np.vstack([body, novy])
        hodnoty = np.append(hodnoty, zmer(novy[0], novy[1], rng))
        historie["body"].append(body.copy())
        historie["hodnoty"].append(hodnoty.copy())

    historie["doporuceni"] = doporuceni_z_modelu(body, hodnoty, delka, amplituda)
    return historie


def doporuceni_z_modelu(body, hodnoty, delka=DELKA_JADRA, amplituda=AMPLITUDA):
    """Doporučený režim = maximum střední hodnoty modelu, ne poslední měření."""
    _, _, kandidati = mrizka_kandidatu()
    mu, _ = gp_posterior(na_jednotkovou(body), hodnoty,
                         na_jednotkovou(kandidati), delka, amplituda)
    return kandidati[int(np.argmax(mu))]


# --- Ukládání obrázků ------------------------------------------------------


def uloz(fig, jmeno: str) -> None:
    """Uloží obrázek jako SVG; s proměnnou OMM_NAHLEDY navíc PNG na kontrolu."""
    fig.savefig(OUT / f"{jmeno}.svg", metadata=SVG_METADATA, bbox_inches="tight")
    nahledy = os.environ.get("OMM_NAHLEDY")
    if nahledy:
        adresar = Path(nahledy)
        adresar.mkdir(parents=True, exist_ok=True)
        fig.savefig(adresar / f"{jmeno}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def uloz_gif(snimky, doby, jmeno: str, dpi: int = 120) -> None:
    """Uloží posloupnost figur jako smyčkovaný GIF.

    `snimky` jsou hotové figury v pořadí přehrávání, `doby` jejich doby
    zobrazení v milisekundách. **První snímek je zároveň statickou zálohou**
    (v PDF nebo v tisku se ukáže jen on), takže do něj patří výsledný stav.
    """
    obrazky = []
    for fig in snimky:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        buffer.seek(0)
        obrazky.append(Image.open(buffer).convert("RGB")
                       .quantize(colors=96, method=Image.MEDIANCUT))
    obrazky[0].save(OUT / f"{jmeno}.gif", save_all=True, append_images=obrazky[1:],
                    duration=list(doby), loop=0, optimize=True, disposal=2)


def krajina(n=241):
    """Mřížka skóre pro vrstevnicové obrázky: vrací (d, T, S)."""
    d = np.linspace(*MEZE[0], n)
    t = np.linspace(*MEZE[1], n)
    dd, tt = np.meshgrid(d, t, indexing="ij")
    return d, t, skore(dd, tt)


# Společné hladiny vrstevnic — dynamický rozsah skóre je velký (roh s vysokou
# dávkou a krátkým intervalem jde hluboko do záporu), takže se hladiny volí
# ručně a stejně ve všech obrázcích.
HLADINY = np.array([-40, -20, -10, 0, 10, 20, 28, 34, 38, 41], dtype=float)
