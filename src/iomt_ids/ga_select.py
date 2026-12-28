"""Seeded 63-bit Genetic Algorithm feature selection with optional elitism."""

from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from iomt_ids.config import RANDOM_STATE
from iomt_ids.metrics import write_json


def random_chromosome(n: int, rng: random.Random) -> list[int]:
    chrom = [rng.randint(0, 1) for _ in range(n)]
    if n and sum(chrom) == 0:
        chrom[rng.randrange(n)] = 1
    return chrom


def single_point_crossover(a: list[int], b: list[int], rng: random.Random) -> tuple[list[int], list[int]]:
    if len(a) != len(b):
        raise ValueError("Chromosomes must have equal length")
    if len(a) < 2:
        return a[:], b[:]
    pt = rng.randint(1, len(a) - 1)
    return a[:pt] + b[pt:], b[:pt] + a[pt:]


def bit_flip_mutation(chrom: list[int], rate: float, rng: random.Random) -> list[int]:
    out = [1 - b if rng.random() < rate else b for b in chrom]
    if out and sum(out) == 0:
        out[rng.randrange(len(out))] = 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/ml_ready_data.pkl"))
    parser.add_argument("--pop", type=int, default=20)
    parser.add_argument("--gen", type=int, default=15)
    parser.add_argument("--crossover", type=float, default=0.70)
    parser.add_argument("--mutation", type=float, default=0.05)
    parser.add_argument("--lam", type=float, default=0.02)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--out", type=Path, default=Path("reports/ga_selected.json"))
    args = parser.parse_args()

    with args.data.open("rb") as f:
        bundle = pickle.load(f)

    X_train, y_train = bundle["X_train"], bundle["y_train"]
    features = list(bundle.get("feature_names", X_train.columns))
    n_feat = len(features)

    n_fit = min(100_000, max(2, len(y_train) // 2))
    n_val = min(100_000, len(y_train) - n_fit)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_fit, test_size=n_val, random_state=args.seed)
    fit_idx, val_idx = next(sss.split(X_train, y_train))

    rng = random.Random(args.seed)
    cache: dict[tuple[int, ...], float] = {}

    def fitness(chrom: list[int]) -> float:
        key = tuple(chrom)
        if key in cache:
            return cache[key]
        cols = [f for f, b in zip(features, chrom) if b]
        if not cols:
            return -1.0
        clf = RandomForestClassifier(
            n_estimators=50,
            max_depth=8,
            class_weight="balanced",
            random_state=args.seed,
            n_jobs=-1,
        )
        clf.fit(X_train.iloc[fit_idx][cols], y_train[fit_idx])
        wf1 = f1_score(y_train[val_idx], clf.predict(X_train.iloc[val_idx][cols]), average="weighted", zero_division=0)
        cache[key] = float(wf1 - args.lam * (len(cols) / n_feat))
        return cache[key]

    pop = [random_chromosome(n_feat, rng) for _ in range(args.pop)]
    best_chrom, best_score, history = pop[0][:], -1.0, []

    for gen in range(1, args.gen + 1):
        scored = sorted(((c, fitness(c)) for c in pop), key=lambda x: x[1], reverse=True)
        if scored[0][1] > best_score:
            best_chrom, best_score = scored[0][0][:], scored[0][1]
        history.append({"generation": gen, "best_fitness": best_score, "n_features": sum(best_chrom)})
        parents = [c for c, _ in scored[: max(2, args.pop // 2)]]
        next_pop = [c[:] for c, _ in scored[: max(0, args.elitism)]]
        while len(next_pop) < args.pop:
            p1, p2 = rng.sample(parents, 2)
            c1, c2 = single_point_crossover(p1, p2, rng) if rng.random() < args.crossover else (p1[:], p2[:])
            next_pop.append(bit_flip_mutation(c1, args.mutation, rng))
            if len(next_pop) < args.pop:
                next_pop.append(bit_flip_mutation(c2, args.mutation, rng))
        pop = next_pop

    selected = [f for f, b in zip(features, best_chrom) if b]
    write_json(
        args.out,
        {
            "best_fitness": best_score,
            "n_selected": len(selected),
            "selected_features": selected,
            "history": history,
        },
    )


if __name__ == "__main__":
    main()