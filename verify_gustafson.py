import json
import os
import sys

LOG_FILES = [
    "logs/task1.jsonl",
    "logs/task2.jsonl",
    "logs/task3.jsonl",
    "logs/task4.jsonl",
]
MIN_RUNTIME_SEC = 5700.0


def main():
    all_records = []
    for path in LOG_FILES:
        if not os.path.exists(path):
            print(f"ОШИБКА: Файл {path} не найден!")
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                print(f"ОШИБКА: Файл {path} пуст!")
                sys.exit(1)
            for line in lines:
                rec = json.loads(line)
                required_keys = [
                    "p", "T_setup", "T_parallel", "T_reduce", "T_p",
                    "alpha_p", "E_weak", "S_scaled", "sha256",
                    "parent_pid", "worker_pids", "parent_rusage"
                ]
                for k in required_keys:
                    if k not in rec:
                        print(f"ОШИБКА: В {path} отсутствует поле {k}")
                        sys.exit(1)
                all_records.append(rec)

    t4_records = [r for r in all_records if r["task"] == "task4_nbody_weak"]
    by_p = {}
    for r in t4_records:
        by_p.setdefault(r["p"], {})[r["mode"]] = r["sha256"]

    for p, modes in by_p.items():
        if "ipc_pool_map" not in modes or "shared_memory" not in modes:
            print(f"ОШИБКА: В Task 4 для p={p} отсутствуют оба режима.")
            sys.exit(1)
        if modes["ipc_pool_map"] != modes["shared_memory"]:
            print(f"ОШИБКА: Хеши Task 4 для p={p} не совпадают!")
            sys.exit(1)

    total_time = sum(r["T_p"] for r in all_records)

    header = f"{'Task':<20} | {'Mode':<13} | {'p':>2} | {'W(p)/W1':>7} | {'T_p (s)':>9} | {'alpha_p':>9} | {'E_weak':>8} | {'S_scaled':>8}"
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for r in all_records:
        mode = r.get("mode", "standard")
        w_ratio = r.get("W_ratio", r["p"])
        print(
            f"{r['task']:<20} | {mode:<13} | {r['p']:>2} | {w_ratio:>7.2f} | "
            f"{r['T_p']:>9.2f} | {r['alpha_p']:>9.5f} | {r['E_weak']:>8.4f} | {r['S_scaled']:>8.4f}"
        )
    print(sep)
    print(f"Суммарное время выполнения всех замеров: {total_time:.2f} сек ({total_time / 60.0:.2f} мин)")
    print("Проверка согласованности хешей Task 4 (IPC vs SharedMemory): PASSED")

    if total_time < MIN_RUNTIME_SEC:
        print(f"ВНИМАНИЕ: Суммарное время ({total_time:.2f}с) меньше требуемых {MIN_RUNTIME_SEC:.0f}с (95 минут)!")
        sys.exit(1)
    else:
        print("Проверка минимального времени выполнения (>= 5700с): PASSED")


if __name__ == "__main__":
    main()
