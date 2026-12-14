"""Запуск одного эксперимента по YAML-конфигурации."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from oracles import QuadraticOracle, LogisticOracle, PortfolioOracle
from methods import GD, AdaptiveStep, Polyak, Nesterov, BacktrackingGD
from utils.metrics import summarize


ORACLES = {
    "quadratic": QuadraticOracle,
    "logistic": LogisticOracle,
    "portfolio": PortfolioOracle,
}
METHODS = {
    "gd": GD,
    "adaptive": AdaptiveStep,
    "polyak": Polyak,
    "nesterov": Nesterov,
    "backtracking": BacktrackingGD,
}


def build_oracle(config):
    return ORACLES[config["type"]](
        **{key: value for key, value in config.items() if key != "type"}
    )


def build_method(config, oracle):
    params = {key: value for key, value in config.items() if key != "type"}
    return METHODS[config["type"]](oracle, **params)


def run_experiment(config):
    seed = int(config.get("seed", 42))
    oracle = build_oracle(config["oracle"])
    method = build_method(config["method"], oracle)

    x0_mode = config.get("run", {}).get("x0", "zeros")
    if x0_mode == "random":
        x0 = np.random.default_rng(seed).standard_normal(oracle.dim)
    else:
        x0 = np.zeros(oracle.dim)

    history = method.run(x0)
    return {"oracle": oracle, "method": method, "history": history, "config": config}


def save_results(result, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = result["config"]
    history = result["history"]
    oracle = result["oracle"]
    method = result["method"]
    run_name = config.get("run", {}).get("name")
    if not run_name:
        run_name = f"{config['oracle']['type']}__{config['method']['type']}__seed{config.get('seed', 42)}"
    path = out / f"{run_name}.json"
    payload = {
        "config": config,
        "f": history.f,
        "grad_norm": history.grad_norm,
        "step_size": history.step_size,
        "x_final": history.x[-1].tolist(),
        "summary": summarize(history, oracle),
        "n_iter": max(len(history.f) - 1, 0),
        "method": method.name,
        "oracle": oracle.name,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    result = run_experiment(config)
    path = save_results(result, args.out or config.get("out_dir", "results/logs"))
    print(f"Метод: {result['method'].name}")
    print(f"Оракул: {result['oracle'].name}")
    print(f"Итераций: {len(result['history'].f) - 1}")
    print(f"Финальная точка: {result['history'].x[-1]}")
    print(f"Финальная норма градиента: {result['history'].grad_norm[-1]:.3e}")
    print(f"Результат сохранён: {path}")


if __name__ == "__main__":
    main()
