# Лабораторная работа №2

## Выбранная задача: безусловная портфельная оптимизация Марковица

Рассматриваются два актива с ожидаемыми доходностями и ковариационной матрицей. Ищется вектор весов, минимизирующий риск с учётом поощрения ожидаемой доходности. Ограничения на сумму и знак весов не вводятся: в этой лабораторной исследуются методы гладкой безусловной оптимизации. Ограничения портфеля относятся к следующей лабораторной работе.

Базовая целевая функция:

```
f(w) = 1/2 * w.T @ Sigma @ w - lambda * mu.T @ w
```

Для улучшения обусловленности используется квадратичная регуляризация:

```
f_alpha(w) = 1/2 * w.T @ Sigma @ w - lambda * mu.T @ w
             + alpha/2 * ||w||^2
```

Реализованы GD, методы Барзилая-Борвейна BB1/BB2, метод Поляка, ускоренный метод Нестерова и градиентный спуск с backtracking line search.

Запускать команды следует из каталога `lab2`:

```bash
python -m scripts.run_experiment --config configs/portfolio_gd.yaml
python -m scripts.run_experiment --config configs/portfolio_bb1.yaml
python -m scripts.run_experiment --config configs/portfolio_polyak.yaml
python -m scripts.run_experiment --config configs/portfolio_nesterov.yaml
python -m scripts.run_experiment --config configs/portfolio_backtracking.yaml

# Все десять экспериментов и графики сравнения
python -m scripts.compare_portfolio
```
