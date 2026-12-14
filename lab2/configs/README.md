# Конфигурации экспериментов

Каждый YAML-файл задаёт один запуск. Команды выполняются из каталога `lab2`:

```bash
python -m scripts.run_experiment --config configs/portfolio_gd.yaml
python -m scripts.run_experiment --config configs/portfolio_bb1.yaml
python -m scripts.run_experiment --config configs/portfolio_regularized_gd.yaml
python -m scripts.run_experiment --config configs/portfolio_regularized_bb1.yaml
python -m scripts.run_experiment --config configs/portfolio_polyak.yaml
python -m scripts.run_experiment --config configs/portfolio_nesterov.yaml
python -m scripts.run_experiment --config configs/portfolio_backtracking.yaml
python -m scripts.run_experiment --config configs/portfolio_regularized_polyak.yaml
python -m scripts.run_experiment --config configs/portfolio_regularized_nesterov.yaml
python -m scripts.run_experiment --config configs/portfolio_regularized_backtracking.yaml

# Все десять запусков и графики сравнения
python -m scripts.compare_portfolio
```

Поддерживаемые оракулы: `quadratic`, `logistic`, `portfolio`.
Поддерживаемые методы: `gd`, `adaptive`, `polyak`, `nesterov`, `backtracking`.

Основные поля:

- `oracle.type` - тип задачи.
- `oracle.*` - параметры задачи.
- `method.type` - алгоритм.
- `method.step` - постоянный шаг GD; `null` означает автоматический выбор 1/L.
- `method.strategy` - вариант BB: `bb1` или `bb2`.
- `method.eta0` - начальный шаг BB; `null` означает 1/L.
- `method.initial_step`, `method.contraction`, `method.armijo` - параметры backtracking.
- `polyak` использует известное значение `f_star` из оракула.
- `nesterov` использует константы `L` и `mu` из оракула.
- `method.max_iter`, `method.tol` - предел итераций и точность по норме градиента.
- `run.x0` - начальная точка: `zeros` или `random`.
- `run.name` - имя файла с результатами.
- `seed` - seed для случайной начальной точки.
- `out_dir` - каталог для JSON-результатов.
