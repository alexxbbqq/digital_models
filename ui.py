"""
Графический интерфейс (Tkinter) для запуска лабораторных работ.

UI — это тонкая обёртка над теми же лабами: он вызывает их main(), перехватывает
текстовый вывод в панель и встраивает созданные графики matplotlib во вкладки.

При этом обычный запуск лаб из консоли продолжает работать как раньше
(там plt.show() открывает отдельные окна). Здесь plt.show() временно отключается,
а фигуры берутся через plt.get_fignums() и встраиваются прямо в окно.

Запуск из любого каталога:
  python /путь/к/digital_models/ui.py
"""

import io
import os
import sys
import runpy
import contextlib

import matplotlib
matplotlib.use("TkAgg")          # бэкенд для встраивания в Tkinter
import matplotlib.pyplot as plt

import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

LABS = {
    "1": ("lab_euler.py", "ЛР 1 — метод Эйлера"),
    "2": ("lab2_methods.py", "ЛР 2 — Эйлер / расш. Эйлер / Рунге–Кутта"),
    "3": ("lab3_approx.py", "ЛР 3 — аппроксимация данных"),
}


def run_lab_capture(filename, extra_args=None):
    """
    Запустить лабу как __main__, перехватив stdout и созданные фигуры.

    Возвращает (текст_вывода, список_фигур).
    """
    path = os.path.join(BASE_DIR, filename)

    plt.close("all")                 # убираем фигуры от прошлого запуска
    real_show = plt.show
    plt.show = lambda *a, **k: None  # не открывать отдельные окна в режиме UI

    old_argv = sys.argv
    sys.argv = [path] + (extra_args or [])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(path, run_name="__main__")
    except Exception as exc:          # покажем ошибку в текстовой панели, не роняя UI
        buf.write(f"\n[Ошибка при выполнении: {exc!r}]\n")
    finally:
        plt.show = real_show
        sys.argv = old_argv

    figs = [plt.figure(n) for n in plt.get_fignums()]
    return buf.getvalue(), figs


class LabApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Лабораторные работы — численные методы")
        self.geometry("1000x680")

        # --- Панель кнопок слева ---
        left = ttk.Frame(self, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(left, text="Запуск лаб", font=("", 12, "bold")).pack(anchor="w", pady=(0, 8))

        ttk.Button(left, text="ЛР 1 — все задачи",
                   command=lambda: self.run("1")).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="ЛР 1 — задача 1",
                   command=lambda: self.run("1", ["1"])).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="ЛР 1 — задача 2",
                   command=lambda: self.run("1", ["2"])).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="ЛР 1 — задача 3",
                   command=lambda: self.run("1", ["3"])).pack(fill=tk.X, pady=2)

        ttk.Separator(left).pack(fill=tk.X, pady=8)
        ttk.Button(left, text="ЛР 2",
                   command=lambda: self.run("2")).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="ЛР 3",
                   command=lambda: self.run("3")).pack(fill=tk.X, pady=2)

        ttk.Separator(left).pack(fill=tk.X, pady=8)
        ttk.Button(left, text="Очистить", command=self.clear).pack(fill=tk.X, pady=2)

        # --- Вкладки справа: «Вывод» + графики ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.text_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.text_tab, text="Вывод")
        self.text = tk.Text(self.text_tab, wrap="none", font=("Consolas", 10))
        yscroll = ttk.Scrollbar(self.text_tab, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._fig_tabs = []          # вкладки с графиками (чтобы удалять при очистке)

    def run(self, key, extra_args=None):
        filename, title = LABS[key]
        self.set_status(f"Выполняется: {title} ...")
        self.update_idletasks()

        text, figs = run_lab_capture(filename, extra_args)

        self.clear_figures()
        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, text or "(пустой вывод)")
        self.notebook.select(self.text_tab)

        for i, fig in enumerate(figs, 1):
            self.add_figure_tab(fig, f"График {i}")

        self.set_status(f"Готово: {title} — графиков: {len(figs)}")

    def add_figure_tab(self, fig, label):
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text=label)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, tab)
        toolbar.update()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._fig_tabs.append(tab)

    def clear_figures(self):
        for tab in self._fig_tabs:
            self.notebook.forget(tab)
            tab.destroy()
        self._fig_tabs.clear()

    def clear(self):
        self.text.delete("1.0", tk.END)
        self.clear_figures()
        self.set_status("Очищено")

    def set_status(self, msg):
        self.title(f"Лабораторные работы — численные методы   |   {msg}")


if __name__ == "__main__":
    LabApp().mainloop()
