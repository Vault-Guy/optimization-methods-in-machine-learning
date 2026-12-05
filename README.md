# Методы оптимизации в машинном обучении

Материалы курса **«Методы оптимизации в машинном обучении»** для совместной программы СМОЛ ГУ и ФКН НИУ ВШЭ, 2026/27 учебный год.

**Автор:** Никита Лукьяненко, старший преподаватель ФКН НИУ ВШЭ.

## Лекции

| № | Тема | PDF | Исходники |
|---|---|---|---|
| 1 | Оптимизация как язык машинного обучения | [PDF](pdf/lecture01_optimization_ml.pdf) | [LaTeX](lectures/lecture01/lecture01_optimization_ml.tex) |
| 2 | Геометрия оптимизации: производная, градиент и гессиан | [PDF](pdf/lecture02_geometry.pdf) | [LaTeX](lectures/lecture02/lecture02_geometry.tex) · [графики](lectures/lecture02/generate_figures.py) |
| 3 | Квадратичная оптимизация: геометрия, спектр и точное решение | [PDF](pdf/lecture03_quadratic.pdf) | [LaTeX](lectures/lecture03/lecture03_quadratic.tex) · [графики](lectures/lecture03/generate_figures.py) |
| 4 | Обусловленность и градиентный спуск: почему алгоритм сходится? | [PDF](pdf/lecture04_conditioning_gd.pdf) | [LaTeX](lectures/lecture04/lecture04_conditioning_gd.tex) · [графики](lectures/lecture04/generate_figures.py) |
| 5 | Выпуклость и условия оптимальности | [PDF](pdf/lecture05_convexity.pdf) | [LaTeX](lectures/lecture05/lecture05_convexity.tex) · [графики](lectures/lecture05/generate_figures.py) |
| 6 | Скорость сходимости градиентного спуска | [PDF](pdf/lecture06_convergence.pdf) | [LaTeX](lectures/lecture06/lecture06_convergence.tex) · [графики](lectures/lecture06/generate_figures.py) |
| 7 | Матричное и автоматическое дифференцирование | [PDF](pdf/lecture07_auto_differentiation.pdf) | [LaTeX](lectures/lecture07/lecture07_auto_differentiation.tex) · [генератор рисунков](lectures/lecture07/generate_figures.py) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/lectures/lecture07/lecture07_illustrations_colab.ipynb) |
| 8 | Выбор шага в градиентных методах: точный поиск, условие Армихо и гарантии | [PDF](pdf/lecture08_step_selection_math.pdf) | [LaTeX](lectures/lecture08/lecture08_step_selection_math.tex) · [графики](lectures/lecture08/generate_figures.py) |
| 9 | Метод Ньютона: от градиента к кривизне | [PDF](pdf/lecture09_newton.pdf) | [LaTeX](lectures/lecture09/lecture09_newton.tex) · [графики](lectures/lecture09/generate_figures.py) |
| 10 | Предобусловливание и геометрия методов оптимизации | [PDF](pdf/lecture10_preconditioning.pdf) | [LaTeX](lectures/lecture10/lecture10_preconditioning.tex) · [графики](lectures/lecture10/generate_figures.py) · [план](lectures/lecture10/plan.md) |
| 11 | Метод тяжёлого шарика | [PDF](pdf/lecture11_heavy_ball.pdf) | [LaTeX](lectures/lecture11/lecture11_heavy_ball.tex) · [графики](lectures/lecture11/generate_figures.py) · [план](lectures/lecture11/plan.md) |
| 12 | Ускоренный метод Нестерова | [PDF](pdf/lecture12_nesterov.pdf) | [LaTeX](lectures/lecture12/lecture12_nesterov.tex) · [графики](lectures/lecture12/generate_figures.py) · [план](lectures/lecture12/plan.md) |

> PDF собираются автоматически GitHub Actions после изменений исходников. Если ссылки временно недоступны сразу после коммита, нужно дождаться завершения workflow **Build course PDFs**.

## Семинары

| № | Тема | Задачи |
|---|---|---|
| 2 | Геометрия оптимизации | [PDF](pdf/seminar02_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar02/seminar02_computational_tasks.ipynb) |
| 3 | Квадратичная оптимизация, обусловленность и градиентный спуск | [PDF](pdf/seminar03_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar03/seminar03_computational_tasks.ipynb) |
| 4 | Гладкость, выпуклость и условия оптимальности | [PDF](pdf/seminar04_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar04/seminar04_computational_tasks.ipynb) |
| 5 | Скорость сходимости градиентного спуска | [PDF](pdf/seminar05_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar05/seminar05_computational_tasks.ipynb) |
| 6 | Матричное и автоматическое дифференцирование | [PDF](pdf/seminar06_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar06/seminar06_computational_tasks.ipynb) |
| 7 | Метод Ньютона и условие Армихо | [PDF](pdf/seminar07_theory.pdf) |
| 8 | Предобусловливание | [PDF](pdf/seminar08_theory.pdf) · [Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/seminars/seminar08/seminar08_computational_tasks.ipynb) · [исходник](seminars/seminar08/seminar08_theory.tex) |
| 9 | Ускоренный метод Нестерова | [PDF](pdf/seminar09_theory.pdf) |

## Домашние лабораторные

| № | Тема | Материалы |
|---|---|---|
| 1 | Геометрия задачи оптимизации и градиентные методы | [описание](labs/lab01/README.md) · [ноутбук](labs/lab01/lab01_geometry_gd.ipynb) · [открыть в Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/labs/lab01/lab01_geometry_gd.ipynb) |
| 2 | Сходимость, автоматическое дифференцирование, выбор шага и метод Ньютона | [описание](labs/lab02/README.md) · [ноутбук](labs/lab02/lab02_optimization_colab.ipynb) · [открыть в Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/labs/lab02/lab02_optimization_colab.ipynb) |
| 3 | Предобусловливание и методы с инерцией | [описание](labs/lab03/README.md) · [ноутбук](labs/lab03/lab03_preconditioning_momentum.ipynb) · [открыть в Colab](https://colab.research.google.com/github/Vault-Guy/optimization-methods-in-machine-learning/blob/main/labs/lab03/lab03_preconditioning_momentum.ipynb) |

Каждая лабораторная хранится в отдельном каталоге `labs/labXX/`; при необходимости внутри неё добавляются `data/` и `assets/`. Решения в публичный репозиторий не выкладываются.

## Структура репозитория

```text
lectures/
  lecture01/
  lecture02/
  lecture03/
  lecture04/
  lecture05/
  lecture06/
  lecture07/
  lecture08/
  lecture09/
  lecture10/
  lecture11/
  lecture12/
seminars/
  seminar02/
    seminar02_theory.tex
    seminar02_computational_tasks.ipynb
  seminar03/
    seminar03_theory.tex
    seminar03_computational_tasks.ipynb
  seminar04/
    README.md
    seminar04_theory.tex
    seminar04_computational_tasks.ipynb
  seminar05/
    seminar05_theory.pdf
    seminar05_computational_tasks.ipynb
  seminar06/
    seminar06_theory.pdf
    seminar06_computational_tasks.ipynb
  seminar08/
    seminar08_theory.tex
    seminar08_theory.pdf
    seminar08_computational_tasks.ipynb
labs/
  lab01/
    README.md
    lab01_geometry_gd.ipynb
pdf/                     # автоматически собранные лекции
.github/workflows/       # автоматическая сборка
```

## Сборка

Подробные инструкции находятся в [BUILD.md](BUILD.md).

Лекция 1 рассчитана на **XeLaTeX**, лекции 2–11 — на **pdfLaTeX**. Графики для лекций 2–11 генерируются соответствующими Python-скриптами. Автоматическая сборка сама получает HSE Beamer theme и сохраняет готовые PDF.

Python-зависимости перечислены в [requirements.txt](requirements.txt).

## Статус курса

Репозиторий обновляется в течение 2026/27 учебного года. Здесь хранятся актуальные версии уже подготовленных лекций и семинарских заданий; лабораторные и следующие темы будут добавляться по мере готовности.
