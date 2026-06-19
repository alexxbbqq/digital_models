"""
Единый запуск лабораторных работ.

Работает из любого каталога: пути берутся относительно самого файла (__file__),
а не текущей рабочей директории.

Примеры:
  python run.py            # показать меню и выбрать лабу
  python run.py 1          # запустить ЛР 1 (все задачи)
  python run.py 1 2        # ЛР 1, только задача 2
  python run.py 2          # запустить ЛР 2
  python run.py 3          # запустить ЛР 3
  python run.py all        # запустить все лабораторные подряд
"""

import os
import sys
import runpy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, BASE_DIR)

LABS = {
    "1": ("lab_euler.py", "ЛР 1 — метод Эйлера (3 задачи)"),
    "2": ("lab2_methods.py", "ЛР 2 — Эйлер, расширенный Эйлер, Рунге–Кутта 4"),
    "3": ("lab3_approx.py", "ЛР 3 — аппроксимация данных"),
}


def run_lab(key, extra_args=None):
    """Запустить лабу по ключу как самостоятельный скрипт (__name__ == '__main__')."""
    filename, title = LABS[key]
    path = os.path.join(BASE_DIR, filename)
    print(f"\n>>> Запуск: {title}\n")
    # Подменяем argv, чтобы лаба (например lab_euler.py 2) увидела свои аргументы.
    sys.argv = [path] + (extra_args or [])
    runpy.run_path(path, run_name="__main__")


def menu():
    print("Доступные лабораторные:")
    for key, (_, title) in LABS.items():
        print(f"  {key}. {title}")
    print("  all. запустить все")
    choice = input("\nВыберите (1/2/3/all): ").strip()
    if choice == "all":
        for key in LABS:
            run_lab(key)
    elif choice in LABS:
        run_lab(choice)
    else:
        print(f"Неизвестный выбор: {choice}")


def main():
    args = sys.argv[1:]
    if not args:
        menu()
        return

    if args[0] == "all":
        for key in LABS:
            run_lab(key)
        return

    key = args[0]
    if key not in LABS:
        print(f"Неизвестная лаба: {key} (доступны: 1, 2, 3, all)")
        return
    # Остальные аргументы передаём внутрь лабы (актуально для ЛР 1: задача 1/2/3).
    run_lab(key, extra_args=args[1:])


if __name__ == "__main__":
    main()
