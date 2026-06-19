"""
ЛР 2. Метод Эйлера, расширенный метод Эйлера и метод Рунге–Кутты 4-го порядка.

Задача Коши:  y' = x + y,  y(0) = 1,  0 <= x <= 1,  шаг h = 0.2
Точное решение:  y(x) = 2 e^x - x - 1

Запуск:
  python lab2_methods.py
"""

import numpy as np
import matplotlib.pyplot as plt


# --- Параметры задачи ---
X0 = 0.0      # начало отрезка
X_END = 1.0   # конец отрезка
Y0 = 1.0      # начальное значение
H = 0.2       # шаг


def f(x, y):
    """Правая часть ОДУ: y' = x + y."""
    return x + y


def exact(x):
    """Точное решение: y(x) = 2 e^x - x - 1."""
    return 2.0 * np.exp(x) - x - 1.0


def euler(f, x0, y0, x_end, h):
    """Метод Эйлера: y_{n+1} = y_n + h f(x_n, y_n)."""
    n = int(round((x_end - x0) / h))
    xs = np.array([x0 + i * h for i in range(n + 1)])
    ys = np.empty(n + 1)
    ys[0] = y0
    for i in range(n):
        ys[i + 1] = ys[i] + h * f(xs[i], ys[i])
    return xs, ys


def improved_euler(f, x0, y0, x_end, h):
    """
    Расширенный (улучшенный) метод Эйлера — метод Хойна.
      предиктор:  ỹ_{n+1} = y_n + h f(x_n, y_n)
      корректор:  y_{n+1} = y_n + h/2 [ f(x_n, y_n) + f(x_{n+1}, ỹ_{n+1}) ]
    """
    n = int(round((x_end - x0) / h))
    xs = np.array([x0 + i * h for i in range(n + 1)])
    ys = np.empty(n + 1)
    ys[0] = y0
    for i in range(n):
        f1 = f(xs[i], ys[i])
        y_pred = ys[i] + h * f1               # предварительное значение
        f2 = f(xs[i + 1], y_pred)
        ys[i + 1] = ys[i] + h / 2.0 * (f1 + f2)
    return xs, ys


def runge_kutta4(f, x0, y0, x_end, h):
    """Метод Рунге–Кутты 4-го порядка."""
    n = int(round((x_end - x0) / h))
    xs = np.array([x0 + i * h for i in range(n + 1)])
    ys = np.empty(n + 1)
    ys[0] = y0
    for i in range(n):
        k1 = h * f(xs[i], ys[i])
        k2 = h * f(xs[i] + h / 2.0, ys[i] + k1 / 2.0)
        k3 = h * f(xs[i] + h / 2.0, ys[i] + k2 / 2.0)
        k4 = h * f(xs[i] + h, ys[i] + k3)
        ys[i + 1] = ys[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return xs, ys


def main():
    xs, y_eul = euler(f, X0, Y0, X_END, H)
    _, y_imp = improved_euler(f, X0, Y0, X_END, H)
    _, y_rk4 = runge_kutta4(f, X0, Y0, X_END, H)
    y_ex = exact(xs)

    # --- Таблица 1: значения ---
    print("Таблица 1. Значения функции")
    print(f"{'x':>5} {'Точное':>14} {'Эйлер':>14} {'Расш. Эйлер':>14} {'Рунге-Кутта':>14}")
    for i in range(len(xs)):
        print(f"{xs[i]:>5.1f} {y_ex[i]:>14.6f} {y_eul[i]:>14.6f} "
              f"{y_imp[i]:>14.6f} {y_rk4[i]:>14.6f}")

    # --- Таблица 2: абсолютные погрешности ---
    d_eul = np.abs(y_ex - y_eul)
    d_imp = np.abs(y_ex - y_imp)
    d_rk4 = np.abs(y_ex - y_rk4)
    print("\nТаблица 2. Абсолютная погрешность  |y_точное - y_прибл|")
    print(f"{'x':>5} {'погр. Эйлер':>16} {'погр. Расш.Эйл':>16} {'погр. Рунге-К':>16}")
    for i in range(len(xs)):
        print(f"{xs[i]:>5.1f} {d_eul[i]:>16.6e} {d_imp[i]:>16.6e} {d_rk4[i]:>16.6e}")

    # --- График: все решения на одном поле ---
    x_dense = np.linspace(X0, X_END, 400)
    plt.figure(figsize=(8, 5))
    plt.plot(x_dense, exact(x_dense), "-", color="black", label="Точное решение")
    plt.plot(xs, y_eul, "o--", label="Метод Эйлера")
    plt.plot(xs, y_imp, "s--", label="Расширенный метод Эйлера")
    plt.plot(xs, y_rk4, "^--", label="Метод Рунге–Кутты 4")
    plt.title("y' = x + y,  y(0) = 1,  h = 0.2")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # --- Вывод ---
    print("\nВывод:")
    print(f"1. Самый точный результат дал метод Рунге–Кутты 4-го порядка")
    print(f"   (погрешность в точке x=1: {d_rk4[-1]:.2e}).")
    print(f"2. Наибольшую погрешность дал метод Эйлера")
    print(f"   (погрешность в точке x=1: {d_eul[-1]:.2e}).")
    print("3. Метод Рунге–Кутты точнее, потому что на каждом шаге использует")
    print("   четыре оценки наклона и имеет 4-й порядок точности (ошибка ~ h^4),")
    print("   тогда как метод Эйлера — только одну оценку и 1-й порядок (~ h).")
    print("4. Уменьшение шага h повышает точность всех методов: погрешность")
    print("   убывает как h^p (p — порядок метода), но растёт число вычислений")
    print("   и, при очень малом h, влияние ошибок округления.")

    plt.show()


if __name__ == "__main__":
    main()
