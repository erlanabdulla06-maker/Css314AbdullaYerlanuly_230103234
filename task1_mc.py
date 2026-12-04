import concurrent.futures
import hashlib
import json
import math
import os
import random
import resource
import time

WORKERS_LIST = [1, 2, 4, 8]
TRIALS = 3
LOG_FILE = "logs/task1.jsonl"


def get_machine_seed(worker_id: int) -> int:
    node = os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "unknown")
    try:
        user = os.getlogin()
    except Exception:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "student"
    raw = f"{node}:{user}:{worker_id}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:16], 16)


def mc_worker(args):
    worker_id, n_samples = args
    seed = get_machine_seed(worker_id)
    rng = random.Random(seed)
    acc = 0.0
    for _ in range(n_samples):
        x1 = rng.random()
        x2 = rng.random()
        x3 = rng.random()
        x4 = rng.random()
        val = math.exp(-0.5 * (x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4)) * math.cos(x1 + x2 - x3 + x4)
        acc += val
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "sum": acc,
        "count": n_samples,
        "ru_utime": rusage.ru_utime,
        "ru_stime": rusage.ru_stime,
        "ru_maxrss": rusage.ru_maxrss,
        "ru_nvcsw": rusage.ru_nvcsw,
        "ru_nivcsw": rusage.ru_nivcsw,
    }


def calibrate_n1(target_min=185.0, target_max=205.0) -> int:
    print("[Task 1] Калибровка N1 для целевого времени 180-210с при p=1...")
    probe_n = 2_000_000
    t0 = time.perf_counter_ns()
    mc_worker((0, probe_n))
    dt = (time.perf_counter_ns() - t0) / 1e9
    rate = probe_n / dt
    target_sec = (target_min + target_max) / 2.0
    n1 = int(rate * target_sec)
    print(f"[Task 1] Пробный замер: {dt:.2f}с -> расчетное N1 = {n1}")
    return n1


def run_trial(p: int, n1: int, trial: int, t1_baseline: float):
    t_start = time.perf_counter_ns()

    t_setup_0 = time.perf_counter_ns()
    tasks = [(w, n1) for w in range(p)]
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=p)
    t_setup = (time.perf_counter_ns() - t_setup_0) / 1e9

    t_par_0 = time.perf_counter_ns()
    results = list(executor.map(mc_worker, tasks))
    t_parallel = (time.perf_counter_ns() - t_par_0) / 1e9

    t_red_0 = time.perf_counter_ns()
    executor.shutdown(wait=True)
    total_sum = sum(r["sum"] for r in results)
    total_count = sum(r["count"] for r in results)
    estimate = total_sum / total_count
    state_hash = hashlib.sha256(f"{p}:{trial}:{total_count}:{estimate:.12f}".encode()).hexdigest()
    t_reduce = (time.perf_counter_ns() - t_red_0) / 1e9

    t_total = (time.perf_counter_ns() - t_start) / 1e9
    if p == 1 and t1_baseline is None:
        t1_baseline = t_total

    alpha_p = (t_setup + t_reduce) / t_total
    e_weak = t1_baseline / t_total
    s_scaled = p - alpha_p * (p - 1)

    parent_ru = resource.getrusage(resource.RUSAGE_SELF)
    record = {
        "task": "task1_mc",
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "N1": n1,
        "N_total": total_count,
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in results],
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "T_p": t_total,
        "alpha_p": alpha_p,
        "E_weak": e_weak,
        "S_scaled": s_scaled,
        "estimate": estimate,
        "sha256": state_hash,
        "parent_rusage": {
            "ru_utime": parent_ru.ru_utime,
            "ru_stime": parent_ru.ru_stime,
            "ru_maxrss": parent_ru.ru_maxrss,
            "ru_nvcsw": parent_ru.ru_nvcsw,
            "ru_nivcsw": parent_ru.ru_nivcsw,
        },
        "workers_rusage": results,
    }
    return record, t1_baseline


def main():
    os.makedirs("logs", exist_ok=True)
    n1 = calibrate_n1()
    t1_baseline = None

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for p in WORKERS_LIST:
            for trial in range(1, TRIALS + 1):
                print(f"[Task 1] Запуск p={p}, прогон {trial}/{TRIALS}...")
                rec, t1_baseline = run_trial(p, n1, trial, t1_baseline)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"  -> T_p={rec['T_p']:.2f}с | alpha_p={rec['alpha_p']:.5f} | "
                    f"E_weak={rec['E_weak']:.3f} | S_scaled={rec['S_scaled']:.3f}"
                )
    print(f"[Task 1] Готово! Логи сохранены в {LOG_FILE}. Сделайте git commit!")


if __name__ == "__main__":
    main()
