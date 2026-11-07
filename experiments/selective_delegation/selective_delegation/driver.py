"""Portable job queue: at most 3 concurrent single-thread workers, explicit PIDs, dependencies."""
import subprocess, time, os, sys
P = sys.executable; env = dict(os.environ, NT="1")
jobs = [("stageA_s0", ["stageA", "0", "2000"], []), ("stageA_s1", ["stageA", "1", "2000"], []),
        ("selective_s0", ["selective", "0"], ["stageA_s0"]), ("noask_s0", ["noask", "0"], ["stageA_s0"]),
        ("selective_s1", ["selective", "1"], ["stageA_s1"]), ("noask_s1", ["noask", "1"], ["stageA_s1"])]
ckpt = {"stageA_s0": "stageA_s0.pt", "stageA_s1": "stageA_s1.pt"}
running, done = {}, set(); pending = list(jobs)
while pending or running:
    for n, p in list(running.items()):
        if p.poll() is not None: done.add(n); print(time.strftime("%H:%M:%S"), "finished", n, "pid", p.pid, "rc", p.returncode, flush=True); del running[n]
    for j in list(pending):
        n, a, deps = j
        if len(running) < 3 and all(d in done or os.path.exists(ckpt[d]) for d in deps):
            p = subprocess.Popen([P, "sd.py"] + a, stdout=open(f"log_{n}.txt", "w"), stderr=subprocess.STDOUT, env=env)
            running[n] = p; pending.remove(j); print(time.strftime("%H:%M:%S"), "started", n, "pid", p.pid, flush=True)
    time.sleep(5)
print("ALLDONE", time.strftime("%H:%M:%S"), flush=True)
