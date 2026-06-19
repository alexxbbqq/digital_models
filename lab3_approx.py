"""
ЛР 3. Аппроксимация экспериментальных данных различными функциями.

Подбираются 6 моделей, для каждой считаются коэффициенты, SSE и RMSE,
строится общий график. Реализация на чистом NumPy (метод наименьших квадратов).

Запуск:
  python lab3_approx.py
"""

import numpy as np
import matplotlib.pyplot as plt


# --- Исходные данные ---
x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
y = np.array([1.10, 1.48, 2.20, 3.05, 4.10, 5.75, 7.90, 10.60])
n = len(x)


def sse(y_true, y_pred):
    """Сумма квадратов ошибок SSE = Σ (y_i - ŷ_i)^2."""
    return float(np.sum((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    """Среднеквадратическая ошибка RMSE = sqrt(SSE / n)."""
    return float(np.sqrt(sse(y_true, y_pred) / len(y_true)))


# ----------------------------------------------------------------------
#  Подбор коэффициентов для каждой модели (МНК)
# ----------------------------------------------------------------------

def fit_linear():
    """y = a x + b."""
    a, b = np.polyfit(x, y, 1)
    pred = lambda t: a * t + b
    return ("Линейная", "y = a*x + b", {"a": a, "b": b}, pred)


def fit_quadratic():
    """y = a x^2 + b x + c."""
    a, b, c = np.polyfit(x, y, 2)
    pred = lambda t: a * t ** 2 + b * t + c
    return ("Квадратичная", "y = a*x^2 + b*x + c", {"a": a, "b": b, "c": c}, pred)


def fit_log():
    """y = a ln(x + 1) + b — линейна по ln(x+1)."""
    L = np.log(x + 1.0)
    a, b = np.polyfit(L, y, 1)
    pred = lambda t: a * np.log(t + 1.0) + b
    return ("Логарифмическая", "y = a*ln(x+1) + b", {"a": a, "b": b}, pred)


def fit_power():
    """y = a (x + 1)^b — линеаризация: ln y = ln a + b ln(x+1)."""
    L = np.log(x + 1.0)
    b, lna = np.polyfit(L, np.log(y), 1)
    a = np.exp(lna)
    pred = lambda t: a * (t + 1.0) ** b
    return ("Степенная", "y = a*(x+1)^b", {"a": a, "b": b}, pred)


def fit_exp():
    """y = a e^(b x) — линеаризация: ln y = ln a + b x."""
    b, lna = np.polyfit(x, np.log(y), 1)
    a = np.exp(lna)
    pred = lambda t: a * np.exp(b * t)
    return ("Экспоненциальная", "y = a*e^(b*x)", {"a": a, "b": b}, pred)


def fit_trig():
    """y = a sin x + b cos x + c — линейный МНК по базису [sin x, cos x, 1]."""
    A = np.column_stack([np.sin(x), np.cos(x), np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b, c = coef
    pred = lambda t: a * np.sin(t) + b * np.cos(t) + c
    return ("Тригонометрическая", "y = a*sin(x) + b*cos(x) + c",
            {"a": a, "b": b, "c": c}, pred)


def main():
    models = [fit_linear(), fit_quadratic(), fit_log(),
              fit_power(), fit_exp(), fit_trig()]

    # --- Таблица результатов ---
    print("Таблица результатов аппроксимации\n")
    print(f"{'Модель':<20} {'Коэффициенты':<40} {'SSE':>12} {'RMSE':>10}")
    print("-" * 86)
    results = []
    for name, formula, coefs, pred in models:
        yhat = pred(x)
        s = sse(y, yhat)
        r = rmse(y, yhat)
        coef_str = ", ".join(f"{k}={v:.4f}" for k, v in coefs.items())
        print(f"{name:<20} {coef_str:<40} {s:>12.5f} {r:>10.5f}")
        results.append((name, formula, s, r))

    # --- Лучшая модель ---
    best = min(results, key=lambda t: t[2])
    print("\nВывод:")
    print(f"Лучше всего данные описывает модель: {best[0]} ({best[1]}),")
    print(f"так как у неё наименьшие SSE = {best[2]:.5f} и RMSE = {best[3]:.5f}.")
    print("Чем меньше SSE/RMSE, тем точнее модель приближает исходные точки.")

    # --- Общий график ---
    t_dense = np.linspace(x.min(), x.max(), 400)
    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, color="black", zorder=5, label="Исходные данные")
    for name, formula, coefs, pred in models:
        plt.plot(t_dense, pred(t_dense), label=name)
    plt.title("Аппроксимация экспериментальных данных")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
