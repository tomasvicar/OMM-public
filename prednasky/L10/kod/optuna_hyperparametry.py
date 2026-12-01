"""Ladění hyperparametrů malé neuronové sítě knihovnou Optuna.

Síť třídí buňky na dva typy podle plochy a kruhovosti (data jsou vymyšlená).
Ladí se šest hyperparametrů, schválně od každého druhu: dvě čísla na
logaritmické škále, dvě celá čísla a dvě kategorie. Jedno vyhodnocení znamená
síť třikrát natrénovat — to je ta pomalá, zašuměná černá skříňka z přednášky.

Optuna sama od sebe použije TPE, tedy totéž, co dělá `tpe_od_nuly.py`.

    cd prednasky/L10/kod && uv run python optuna_hyperparametry.py
"""

import numpy as np
import optuna
import torch
from torch import nn

SEED = 7
EPOCH = 25             # krátký trénink, ať ukázka doběhne za minutu až dvě
POCET_POKUSU = 30      # rozpočet: kolik nastavení se vůbec vyzkouší

torch.set_num_threads(1)                                   # ať čísla vyjdou vždy stejně
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Data: 600 buněk, dva příznaky, značka typu 0/1 s trochou šumu.
rng = np.random.default_rng(SEED)
plocha = rng.uniform(30.0, 170.0, 600)
kruhovost = rng.uniform(0.45, 1.0, 600)
z1, z2 = (plocha - 100.0) / 40.0, (kruhovost - 0.72) / 0.16
hranice = 1.3 * z1 - 1.5 * z2 + 0.6 * z1 * z2 + 0.2        # zakřivená hranice mezi typy
y = (rng.uniform(size=600) < 1 / (1 + np.exp(-1.8 * hranice))).astype(np.float32)
X = np.column_stack([plocha, kruhovost]).astype(np.float32)


def krizova_validace(eta, reg, sirka, vrstev, davka, optim):
    """Jedno drahé vyhodnocení: třikrát natrénuj síť, vrať průměrnou přesnost."""
    tretiny = np.array_split(np.random.default_rng(SEED).permutation(len(X)), 3)
    presnosti = []
    for i, validacni in enumerate(tretiny):
        trenovaci = np.ones(len(X), dtype=bool)
        trenovaci[validacni] = False
        prumer, odchylka = X[trenovaci].mean(axis=0), X[trenovaci].std(axis=0)
        X_tren = torch.tensor((X[trenovaci] - prumer) / odchylka)
        y_tren = torch.tensor(y[trenovaci])
        X_val = torch.tensor((X[validacni] - prumer) / odchylka)
        y_val = torch.tensor(y[validacni])

        # síť: `vrstev` skrytých vrstev po `sirka` neuronech
        torch.manual_seed(SEED + i)
        vrstvy, vstup = [], 2
        for _ in range(vrstev):
            vrstvy += [nn.Linear(vstup, sirka), nn.Tanh()]
            vstup = sirka
        sit = nn.Sequential(*vrstvy, nn.Linear(vstup, 1))

        if optim == "adam":
            optimizer = torch.optim.Adam(sit.parameters(), lr=eta, weight_decay=reg)
        else:
            optimizer = torch.optim.SGD(sit.parameters(), lr=eta, momentum=0.9,
                                        weight_decay=reg)

        michani = torch.Generator().manual_seed(SEED + i)
        for _ in range(EPOCH):
            poradi = torch.randperm(len(X_tren), generator=michani)
            for zacatek in range(0, len(X_tren), davka):
                vyber = poradi[zacatek:zacatek + davka]
                optimizer.zero_grad()
                ztrata = nn.functional.binary_cross_entropy_with_logits(
                    sit(X_tren[vyber]).squeeze(1), y_tren[vyber])
                ztrata.backward()
                optimizer.step()

        with torch.no_grad():
            spravne = (sit(X_val).squeeze(1) > 0).float() == y_val
        presnosti.append(float(spravne.float().mean()))
    return float(np.mean(presnosti))


def ucel(trial):
    eta = trial.suggest_float("eta", 1e-4, 3e-1, log=True)       # rychlost učení
    reg = trial.suggest_float("reg", 1e-6, 1e-1, log=True)       # regularizace
    sirka = trial.suggest_int("sirka", 4, 64)                    # šířka vrstvy
    vrstev = trial.suggest_int("vrstev", 1, 3)                   # počet vrstev
    davka = trial.suggest_categorical("davka", [8, 16, 32, 64])  # velikost dávky
    optim = trial.suggest_categorical("optim", ["adam", "sgd"])
    # jedno drahé vyhodnocení: třikrát natrénovat síť
    return krizova_validace(eta, reg, sirka, vrstev, davka, optim)


if __name__ == "__main__":
    # TPE je výchozí sampler; píšeme ho výslovně jen kvůli pevnému seedu.
    studie = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
    studie.optimize(ucel, n_trials=POCET_POKUSU)

    for pokus in studie.trials:
        print(f"pokus {pokus.number + 1:2d}: přesnost {pokus.value:.3f}")
    print(f"\nnejlepší: pokus {studie.best_trial.number + 1}, přesnost {studie.best_value:.3f}")
    print(studie.best_params)

    # Které hyperparametry rozhodovaly? (Přesnost je z validačních dat, na
    # kterých se ladilo — poctivé číslo dá až testovací sada.)
    print(optuna.importance.get_param_importances(
        studie, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=SEED)))
