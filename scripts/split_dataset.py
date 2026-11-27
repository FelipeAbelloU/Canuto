"""Divide el dataset en entrenamiento (80%), validacion (10%) y prueba (10%), al azar con semilla fija.

Uso:
    python scripts/split_dataset.py
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser(description="Split 80/10/10 del dataset")
    p.add_argument("--dataset", default=str(ROOT / "data/dataset/dataset_alpaca.json"))
    p.add_argument("--train-out", default=str(ROOT / "data/dataset/train.json"))
    p.add_argument("--val-out", default=str(ROOT / "data/dataset/val.json"))
    p.add_argument("--test-out", default=str(ROOT / "data/dataset/test.json"))
    p.add_argument("--val-frac", type=float, default=0.10, help="Fraccion para validacion")
    p.add_argument("--test-frac", type=float, default=0.10, help="Fraccion para prueba")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)

    # se parte cada familia por separado: asi las pequeñas (E, P) caen en los tres conjuntos
    por_familia = defaultdict(list)
    for par in data:
        por_familia[par["familia"]].append(par)

    # con la misma semilla el orden sale igual en cada corrida y la prueba no cambia
    rng = random.Random(args.seed)
    train, val, test = [], [], []
    for familia in sorted(por_familia):
        pares = por_familia[familia]
        rng.shuffle(pares)
        n_test = round(len(pares) * args.test_frac)
        n_val = round(len(pares) * args.val_frac)
        test += pares[:n_test]
        val += pares[n_test:n_test + n_val]
        train += pares[n_test + n_val:]

    for path, part in [(args.train_out, train), (args.val_out, val), (args.test_out, test)]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False, indent=2)

    print(f"Total: {len(data)} pares")
    print(f"  Entrenamiento: {len(train)} -> {args.train_out}")
    print(f"  Validacion:    {len(val)} -> {args.val_out}")
    print(f"  Prueba:        {len(test)} -> {args.test_out}")


if __name__ == "__main__":
    main()
