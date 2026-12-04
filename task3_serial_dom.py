import concurrent.futures
import hashlib
import json
import os
import resource
import time

WORKERS_LIST = [1, 2, 4, 8]
TRIALS = 2
LOG_FILE = "logs/task3.jsonl"


def serial_dom_worker(args):
    worker_id, k1 = args
    candidates = []
    for i in range(k1):
        payload = f"{worker_id}:{i}".encode("utf-8")
        h = hashlib.sha256(payload).digest()
        prefix = int.from_bytes(h[:4], "big")
        if (prefix & 0x7) == 0:
            candidates.append((prefix, worker_id, i, h[4:12].hex()))

    rusage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "candidates": candidates,
        "ru_utime": rusage.ru_utime,
        "ru_stime": rusage.ru_stime,
        "ru_maxrss": rusage.ru_maxrss,
        "ru_nvcsw": rusage.ru_nvcsw,
        "ru_nivcsw": rusage.ru_nivcsw,
    }


def calibrate_k1(target_sec=150.0) -> int:
    print("[Task 3] Калибровка K1 для целевого времени ~150с при p=1...")
    probe_k = 300_000
    t0 = time.perf_counter_ns()
    res = serial_dom_worker((0, probe_k))
    _ = sorted(res["candidates"], key=lambda x: (x[0], x[3], x[1], x[2]))
    dt = (time.perf_counter_ns() - t0) / 1e9
    k1 = int(probe_k * (target_sec / dt))
    print(f"[Task 3] Пробный замер: {dt:.2f}с -> K1 = {k1}")
    return k1


def run_trial(p: int, k1: int, trial: int, t1_baseline: float):
    t_start = time.perf_counter_ns()

    t_setup_0 = time.perf_counter_ns()
    tasks = [(w, k1) for w in range(p)]
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=p)
    t_setup = (time.perf_counter_ns() - t_setup_0) / 1e9

    t_par_0 = time.perf_counter_ns()
    raw_results = list(executor.map(serial_dom_worker, tasks))
    t_parallel = (time.perf_counter_ns() - t_par_0) / 1e9

    t_red_0 = time.perf_counter_ns()
    executor.shutdown(wait=True)

    merged = []
    worker_meta = []
    for r in raw_results:
        merged.extend(r["candidates"])
        worker_meta.append({k: v for k, v in r.items() if k != "candidates"})

    seen = set()
    unique_items = []
    for item in merged:
        key = (item[0], item[3])
        if key not in seen:
            seen.add(key)
            unique_items.append(item)

    unique_items.sort(key=lambda x: (x[0], x[3], x[1], x[2]))

    corr_acc = 0
    for i in range(1, len(unique_items)):
        corr_acc = (corr_acc ^ (unique_items[i][0] - unique_items[i - 1][0])) & 0xFFFFFFFFFFFFFFFF

    state_hash = hashlib.sha256(f"{p}:{trial}:{len(unique_items)}:{corr_acc}".encode()).hexdigest()
    t_reduce = (time.perf_counter_ns() - t_red_0) / 1e9

    t_total = (time.perf_counter_ns() - t_start) / 1e9
    if p == 1 and t1_baseline is None:
        t1_baseline = t_total

    alpha_p = (t_setup + t_reduce) / t_total
    e_weak = t1_baseline / t_total
    s_scaled = p - alpha_p * (p - 1)

    parent_ru = resource.getrusage(resource.RUSAGE_SELF)
    record = {
        "task": "task3_serial_dom",
        "p": p,
        "trial": trial,
        "W_ratio": p,
        "K1": k1,
        "K_total": p * k1,
        "unique_merged": len(unique_items),
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in worker_meta],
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
        "workers_rusage": worker_meta,
    }
    return record, t1_baseline


def main():
    os.makedirs("logs", exist_ok=True)
    k1 = calibrate_k1()
    t1_baseline = None

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for p in WORKERS_LIST:
            for trial in range(1, TRIALS + 1):
                print(f"[Task 3] Запуск p={p}, прогон {trial}/{TRIALS}...")
                rec, t1_baseline = run_trial(p, k1, trial, t1_baseline)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"  -> T_p={rec['T_p']:.2f}с | T_reduce={rec['T_reduce']:.2f}с | "
                    f"alpha_p={rec['alpha_p']:.5f} | S_scaled={rec['S_scaled']:.3f}"
                )
    print(f"[Task 3] Готово! Логи сохранены в {LOG_FILE}. Сделайте git commit!")


if __name__ == "__main__":
    main()
