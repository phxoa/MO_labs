"""Сравнение пяти методов для исходной и регуляризованной портфельной задачи."""

from pathlib import Path
from copy import copy
import yaml

from scripts.run_experiment import run_experiment, save_results
from utils.plotting import plot_convergence, plot_grad_norm, plot_trajectories_2d


CONFIGS = [
    "configs/portfolio_gd.yaml",
    "configs/portfolio_bb1.yaml",
    "configs/portfolio_polyak.yaml",
    "configs/portfolio_nesterov.yaml",
    "configs/portfolio_backtracking.yaml",
    "configs/portfolio_regularized_gd.yaml",
    "configs/portfolio_regularized_bb1.yaml",
    "configs/portfolio_regularized_polyak.yaml",
    "configs/portfolio_regularized_nesterov.yaml",
    "configs/portfolio_regularized_backtracking.yaml",
]


def main():
    results = {}
    out = Path("results/portfolio")
    out.mkdir(parents=True, exist_ok=True)

    for config_path in CONFIGS:
        config = yaml.safe_load(Path(config_path).read_text())
        result = run_experiment(config)
        name = config["run"]["name"]
        results[name] = result
        save_results(result, out)

    methods = ["gd", "bb1", "polyak", "nesterov", "backtracking"]
    for prefix, regularized in [("original", False), ("regularized", True)]:
        names = [
            f"portfolio_{'regularized_' if regularized else ''}{method}"
            for method in methods
        ]
        histories = {name: results[name]["history"] for name in names}
        oracle = results[names[0]]["oracle"]

        gaps = {}
        for name, history in histories.items():
            gap_history = copy(history)
            gap_history.f = [max(value - oracle.info.f_star, 1e-16)
                             for value in history.f]
            gaps[name] = gap_history

        plot_convergence(
            gaps, out / "plots" / f"{prefix}_objective_gap.png",
            ylabel="f(w) - f*", title=f"{prefix}: objective gap"
        )
        plot_grad_norm(
            histories, out / "plots" / f"{prefix}_gradient_norm.png",
            tol=1e-8, title=f"{prefix}: gradient norm"
        )
        plot_trajectories_2d(
            oracle, histories, out / "plots" / f"{prefix}_trajectories.png",
            title=f"{prefix}: optimization trajectories"
        )

    print("Эксперименты сохранены в results/portfolio")
    print("Графики сохранены в results/portfolio/plots")


if __name__ == "__main__":
    main()
