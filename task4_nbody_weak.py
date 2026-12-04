import array
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import random
import resource
import time

WORKERS_LIST = [1, 2, 4, 8]
TIMESTEPS = 25
DT = 0.01
SOFTENING = 1e-4
LOG_FILE = "logs/task4.jsonl"


def init_particles(n: int):
    rng = random.Random(42)
    pos = [0.0] * (3 * n)
    vel = [0.0] * (3 * n)
    for i in range(n):
        pos[3 * i] = rng.uniform(-10.0, 10.0)
        pos[3 * i + 1] = rng.uniform(-10.0, 10.0)
        pos[3 * i + 2] = rng.uniform(-10.0, 10.0)
        vel[3 * i] = rng.uniform(-0.1, 0.1)
        vel[3 * i + 1] = rng.uniform(-0.1, 0.1)
        vel[3 * i + 2] = rng.uniform(-0.1, 0.1)
    return pos, vel


def compute_chunk(pos, vel, start: int, end: int, n: int):
    new_pos = [0.0] * (3 * (end - start))
    new_vel = [0.0] * (3 * (end - start))
    for idx, i in enumerate(range(start, end)):
        xi = pos[3 * i]
        yi = pos[3 * i + 1]
        zi = pos[3 * i + 2]
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j in range(n):
            if i == j:
                continue
            dx = pos[3 * j] - xi
            dy = pos[3 * j + 1] - yi
            dz = pos[3 * j + 2] - zi
            dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING
            inv_dist = 1.0 / math.sqrt(dist_sq)
            inv_dist3 = inv_dist * inv_dist * inv_dist
            ax += dx * inv_dist3
            ay += dy * inv_dist3
            az += dz * inv_dist3

        vx = vel[3 * i] + ax * DT
        vy = vel[3 * i + 1] + ay * DT
        vz = vel[3 * i + 2] + az * DT
        new_vel[3 * idx] = vx
        new_vel[3 * idx + 1] = vy
        new_vel[3 * idx + 2] = vz
        new_pos[3 * idx] = xi + vx * DT
        new_pos[3 * idx + 1] = yi + vy * DT
        new_pos[3 * idx + 2] = zi + vz * DT
    return start, end, new_pos, new_vel


def _ipc_step_worker(args):
    pos, vel, start, end, n = args
    res = compute_chunk(pos, vel, start, end, n)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return res, {
        "pid": os.getpid(),
        "ru_utime": ru.ru_utime,
        "ru_stime": ru.ru_stime,
        "ru_maxrss": ru.ru_maxrss,
        "ru_nvcsw": ru.ru_nvcsw,
        "ru_nivcsw": ru.ru_nivcsw,
    }


def run_ipc_variant(p: int, n: int, t1_baseline: float):
    t_start = time.perf_counter_ns()

    t_setup_0 = time.perf_counter_ns()
    pos, vel = init_particles(n)
    chunks = []
    base, rem = divmod(n, p)
    cur = 0
    for w in range(p):
        sz = base + (1 if w < rem else 0)
        chunks.append((cur, cur + sz))
        cur += sz
    pool = mp.Pool(processes=p)
    t_setup = (time.perf_counter_ns() - t_setup_0) / 1e9

    t_par_0 = time.perf_counter_ns()
    last_ru = []
    for _ in range(TIMESTEPS):
        tasks = [(pos, vel, s, e, n) for (s, e) in chunks]
        step_out = pool.map(_ipc_step_worker, tasks)
        last_ru = []
        for (s, e, npos, nvel), ru in step_out:
            pos[3 * s : 3 * e] = npos
            vel[3 * s : 3 * e] = nvel
            last_ru.append(ru)
    t_parallel = (time.perf_counter_ns() - t_par_0) / 1e9

    t_red_0 = time.perf_counter_ns()
    pool.close()
    pool.join()
    digest_str = ",".join(f"{x:.8f}" for x in pos[:30]) + f"|{sum(pos):.8f}|{sum(vel):.8f}"
    state_hash = hashlib.sha256(digest_str.encode()).hexdigest()
    t_reduce = (time.perf_counter_ns() - t_red_0) / 1e9

    t_total = (time.perf_counter_ns() - t_start) / 1e9
    if p == 1 and t1_baseline is None:
        t1_baseline = t_total

    alpha_p = (t_setup + t_reduce) / t_total
    e_weak = t1_baseline / t_total
    s_scaled = p - alpha_p * (p - 1)
    parent_ru = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "task": "task4_nbody_weak",
        "mode": "ipc_pool_map",
        "p": p,
        "W_ratio": round((n / round(n / math.sqrt(p))) ** 2, 4),
        "N": n,
        "timesteps": TIMESTEPS,
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in last_ru],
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
        "workers_rusage": last_ru,
    }, t1_baseline


def _shm_worker(wid, p, start, end, n, shm_pos_name, shm_vel_name, shm_npos_name, shm_nvel_name, barrier, out_q):
    shm_pos = shared_memory.SharedMemory(name=shm_pos_name)
    shm_vel = shared_memory.SharedMemory(name=shm_vel_name)
    shm_npos = shared_memory.SharedMemory(name=shm_npos_name)
    shm_nvel = shared_memory.SharedMemory(name=shm_nvel_name)

    pos_view = memoryview(shm_pos.buf).cast("d")
    vel_view = memoryview(shm_vel.buf).cast("d")
    npos_view = memoryview(shm_npos.buf).cast("d")
    nvel_view = memoryview(shm_nvel.buf).cast("d")

    for _ in range(TIMESTEPS):
        for i in range(start, end):
            xi = pos_view[3 * i]
            yi = pos_view[3 * i + 1]
            zi = pos_view[3 * i + 2]
            ax = 0.0
            ay = 0.0
            az = 0.0
            for j in range(n):
                if i == j:
                    continue
                dx = pos_view[3 * j] - xi
                dy = pos_view[3 * j + 1] - yi
                dz = pos_view[3 * j + 2] - zi
                dist_sq = dx * dx + dy * dy + dz * dz + SOFTENING
                inv_dist = 1.0 / math.sqrt(dist_sq)
                inv_dist3 = inv_dist * inv_dist * inv_dist
                ax += dx * inv_dist3
                ay += dy * inv_dist3
                az += dz * inv_dist3

            vx = vel_view[3 * i] + ax * DT
            vy = vel_view[3 * i + 1] + ay * DT
            vz = vel_view[3 * i + 2] + az * DT
            nvel_view[3 * i] = vx
            nvel_view[3 * i + 1] = vy
            nvel_view[3 * i + 2] = vz
            npos_view[3 * i] = xi + vx * DT
            npos_view[3 * i + 1] = yi + vy * DT
            npos_view[3 * i + 2] = zi + vz * DT

        barrier.wait()
        for k in range(3 * start, 3 * end):
            pos_view[k] = npos_view[k]
            vel_view[k] = nvel_view[k]
        barrier.wait()

    ru = resource.getrusage(resource.RUSAGE_SELF)
    out_q.put({
        "pid": os.getpid(),
        "ru_utime": ru.ru_utime,
        "ru_stime": ru.ru_stime,
        "ru_maxrss": ru.ru_maxrss,
        "ru_nvcsw": ru.ru_nvcsw,
        "ru_nivcsw": ru.ru_nivcsw,
    })

    pos_view.release()
    vel_view.release()
    npos_view.release()
    nvel_view.release()
    shm_pos.close()
    shm_vel.close()
    shm_npos.close()
    shm_nvel.close()


def run_shm_variant(p: int, n: int, t1_baseline: float):
    t_start = time.perf_counter_ns()

    t_setup_0 = time.perf_counter_ns()
    pos, vel = init_particles(n)
    nbytes = 3 * n * 8
    shm_pos = shared_memory.SharedMemory(create=True, size=nbytes)
    shm_vel = shared_memory.SharedMemory(create=True, size=nbytes)
    shm_npos = shared_memory.SharedMemory(create=True, size=nbytes)
    shm_nvel = shared_memory.SharedMemory(create=True, size=nbytes)

    memoryview(shm_pos.buf).cast("d")[:] = array.array("d", pos)
    memoryview(shm_vel.buf).cast("d")[:] = array.array("d", vel)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p)
    out_q = ctx.Queue()
    procs = []
    base, rem = divmod(n, p)
    cur = 0
    for w in range(p):
        sz = base + (1 if w < rem else 0)
        proc = ctx.Process(
            target=_shm_worker,
            args=(w, p, cur, cur + sz, n, shm_pos.name, shm_vel.name, shm_npos.name, shm_nvel.name, barrier, out_q),
        )
        procs.append(proc)
        cur += sz
    t_setup = (time.perf_counter_ns() - t_setup_0) / 1e9

    t_par_0 = time.perf_counter_ns()
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    t_parallel = (time.perf_counter_ns() - t_par_0) / 1e9

    t_red_0 = time.perf_counter_ns()
    workers_ru = [out_q.get() for _ in range(p)]
    final_pos = list(memoryview(shm_pos.buf).cast("d"))
    final_vel = list(memoryview(shm_vel.buf).cast("d"))
    digest_str = ",".join(f"{x:.8f}" for x in final_pos[:30]) + f"|{sum(final_pos):.8f}|{sum(final_vel):.8f}"
    state_hash = hashlib.sha256(digest_str.encode()).hexdigest()

    for s in (shm_pos, shm_vel, shm_npos, shm_nvel):
        s.close()
        s.unlink()
    t_reduce = (time.perf_counter_ns() - t_red_0) / 1e9

    t_total = (time.perf_counter_ns() - t_start) / 1e9
    if p == 1 and t1_baseline is None:
        t1_baseline = t_total

    alpha_p = (t_setup + t_reduce) / t_total
    e_weak = t1_baseline / t_total
    s_scaled = p - alpha_p * (p - 1)
    parent_ru = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "task": "task4_nbody_weak",
        "mode": "shared_memory",
        "p": p,
        "W_ratio": round((n / round(n / math.sqrt(p))) ** 2, 4),
        "N": n,
        "timesteps": TIMESTEPS,
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in workers_ru],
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
        "workers_rusage": workers_ru,
    }, t1_baseline


def calibrate_n1(target_sec=160.0) -> int:
    print("[Task 4] Калибровка N1 (O(N^2)) для целевого времени ~160с за 25 шагов при p=1...")
    probe_n = 700
    pos, vel = init_particles(probe_n)
    t0 = time.perf_counter_ns()
    for _ in range(3):
        _, _, pos, vel = compute_chunk(pos, vel, 0, probe_n, probe_n)
    dt_3steps = (time.perf_counter_ns() - t0) / 1e9
    dt_25steps = dt_3steps * (TIMESTEPS / 3.0)
    n1 = int(round(probe_n * math.sqrt(target_sec / dt_25steps)))
    print(f"[Task 4] Пробный замер (25 шагов): {dt_25steps:.2f}с -> N1 = {n1} частиц")
    return n1


def main():
    os.makedirs("logs", exist_ok=True)
    n1 = calibrate_n1()
    t1_ipc = None
    t1_shm = None

    with open(LOG_FILE, "w", encoding="utf-8") as f:
        for p in WORKERS_LIST:
            n_p = int(round(math.sqrt(p) * n1))
            print(f"[Task 4] Запуск p={p}, N(p)={n_p} (режим IPC Pool.map)...")
            rec_ipc, t1_ipc = run_ipc_variant(p, n_p, t1_ipc)
            f.write(json.dumps(rec_ipc) + "\n")
            f.flush()
            print(f"  -> [IPC] T_p={rec_ipc['T_p']:.2f}с | E_weak={rec_ipc['E_weak']:.3f}")

            print(f"[Task 4] Запуск p={p}, N(p)={n_p} (режим SharedMemory)...")
            rec_shm, t1_shm = run_shm_variant(p, n_p, t1_shm)
            f.write(json.dumps(rec_shm) + "\n")
            f.flush()
            print(f"  -> [SHM] T_p={rec_shm['T_p']:.2f}с | E_weak={rec_shm['E_weak']:.3f}")

            assert rec_ipc["sha256"] == rec_shm["sha256"], (
                f"Несовпадение хешей при p={p}: {rec_ipc['sha256']} != {rec_shm['sha256']}"
            )
            print(f"  -> Хеши IPC и SharedMemory идентичны: {rec_shm['sha256'][:16]}...")

    print(f"[Task 4] Готово! Логи сохранены в {LOG_FILE}. Сделайте git commit!")


if __name__ == "__main__":
    main()
