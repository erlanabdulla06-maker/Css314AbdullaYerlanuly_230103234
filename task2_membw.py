import array
import concurrent.futures
import hashlib
import json
import os
import resource
import time

WORKERS_LIST = [1, 2, 4, 8]
TRIALS = 2
SWEEPS = 40
LOG_FILE = "logs/task2.jsonl"


def membw_worker(args):
    worker_id, m1, sweeps = args
    buf = array.array("Q", ((i * 6364136223846793005 + worker_id) & 0xFFFFFFFFFFFFFFFF for i in range(m1)))
    mask = m1 - 1
    stride = 104729

    for s in range(sweeps):
        idx = (s * 7919 + worker_id * 131) & mask
        for _ in range(m1):
            val = buf[idx]
            val = ((val ^ (val >> 13)) * 0xBF58476D1CE4E5B9 + s) & 0xFFFFFFFFFFFFFFFF
            buf[idx] = val
            idx = (idx + stride) & mask

    checksum = 0
    for i in range(0, m1, 1024):
        checksum ^= buf[i]

    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "checksum": checksum,
        "ru_utime": rusage.ru_utime,
        "ru_stime": rusage.ru_stime,
        "ru_maxrss": rusage.ru_maxrss,
        "ru_nvcsw": rusage.ru_nvcsw,
        "ru_nivcsw": rusage.ru_nivcsw,
    }


def calibrate_m1(target_sec=150.0) -> int:
    print("[Task 2] Калибровка M1 (степень двойки) для целевого времени ~150с при p=1...")
    probe_m = 1 << 19
    t0 = time.perf_counter_ns()
    membw_worker((0, probe_m, 10))
    dt = (time.perf_counter_ns() - t0) / 1e9
    est_elements = probe_m * (target_sec / dt) * (10.0 / SWEEPS)
    power = max(22, round(est_elements).bit_length() - 1)
    m1 = 1 << power
    print(f"[Task 2] Пробный замер: {dt:.2f}с -> M1 = {m1} элементов ({m1 * 8 / (1024**2):.1f} МБ на воркер)")
    return m1


def run_trial(p: int, m1: int, trial: int, t1_baseline: float):
    t_start = time.perf_counter_ns()

    t_setup_0 = time.perf_counter_ns()
    tasks = [(w, m1, SWEEPS) for w in range(p)]
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=p)
    t_setup = (time.perf_counter_ns() - t_setup_0) / 1e9

    t_par_0 = time.perf_counter_ns()
    results = list(executor.map(membw_worker, tasks))
    t_parallel = (time.perf_counter_ns() - t_par_0) / 1e9

    t_red_0 = time.perf_counter_ns()
    executor.shutdown(wait=True)
    combined_xor = 0
    for r in results:
        combined_xor ^= r["checksum"]
    state_hash = hashlib.sha256(f"{p}:{trial}:{m1}:{combined_xor}".encode()).hexdigest()
    t_reduce = (time.perf_counter_ns() - t_red_0) / 1e9

    t_total = (time.perf_counter_ns() - t_start) / 1e9
    if p == 1 and t1_baseline is None:
        t1_baseline = t_total

    alpha_p = (t_setup + t_reduce) / t_total
    e_weak = t1_baseline / t_total
    s_scaled = p - alpha_p * (p - 1)

    parent_ru = resource.getrusage(resource.RUSAGE_SELF)
    record = {
        "task": "task2_membw",
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "M1": m1,
        "M_total": p * m1,
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in results],
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "T_p": t_total,
        "alpha_p": alpha_p,
        "E_weak": e_weak,
        "S_scaled": s_scaled,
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
    m1 = calibrate_m1()
    t1_baseline = None

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for p in WORKERS_LIST:
            for trial in range(1, TRIALS + 1):
                print(f"[Task 2] Запуск p={p}, прогон {trial}/{TRIALS}...")
                rec, t1_baseline = run_trial(p, m1, trial, t1_baseline)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"  -> T_p={rec['T_p']:.2f}с | alpha_p={rec['alpha_p']:.5f} | "
                    f"E_weak={rec['E_weak']:.3f} | S_scaled={rec['S_scaled']:.3f}"
                )
    print(f"[Task 2] Готово! Логи сохранены в {LOG_FILE}. Сделайте git commit!")


if __name__ == "__main__":
    main()
