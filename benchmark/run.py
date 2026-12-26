"""Times Bloodnet against PyTorch, JAX and TensorFlow on the same training jobs, on the CPU.

    pip install torch jax optax tensorflow
    python run.py

The last two jobs need experiments/get_data.py and the programs built as described in experiments/.
Only training is timed, not start-up, loading or compiling. Each library runs in every way listed here.
"""
import os, re, statistics, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))
top = os.path.dirname(here)
exe = ".exe" if os.name == "nt" else ""
one = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "ONE_THREAD": "1"}
whole = {"WHOLE_LOOP": "1"}


def python(name, env={}, *more):
    return [sys.executable, os.path.join(here, name), *more], env


def cnn(job):
    return {
        "Bloodnet": ([os.path.join(top, job + exe)], {}),
        "JAX": python("cnn_jax.py", {}, job),
        "PyTorch": python("cnn_torch.py", {}, job),
        "PyTorch, channels last": python("cnn_torch.py", {"CHANNELS_LAST": "1"}, job),
    }


TRANSFORMER = {
    "Bloodnet": ([os.path.join(top, "writer" + exe)], {}),
    "JAX": python("transformer_jax.py"),
    "JAX, whole loop compiled": python("transformer_jax.py", whole),
    "PyTorch": python("transformer_torch.py"),
    "PyTorch, 6 threads": python("transformer_torch.py", {"THREADS": "6"}),
    "PyTorch, 1 thread": python("transformer_torch.py", one),
}
NET = {
    "Bloodnet": ([os.path.join(top, "digits" + exe)], {}),
    "JAX": python("net_jax.py"),
    "JAX, whole loop compiled": python("net_jax.py", whole),
    "PyTorch": python("net_torch.py"),
    "PyTorch, 1 thread": python("net_torch.py", one),
    "TensorFlow (Keras)": python("net_keras.py"),
    "TensorFlow (Keras, XLA)": python("net_keras.py", {"XLA": "1"}),
}
tales, digits = (os.path.join(top, "data", f) for f in ("tales.txt", "digits.csv"))
real = os.path.join(top, "experiments", "data")
JOBS = {
    "transformer": ("small transformer, 1000 steps", TRANSFORMER, [tales, "1000"], 5),
    "small": ("64-128-10 net, 30 epochs", NET, [digits, "30", "128"], 5),
    "large": ("64-512-512-10 net, 10 epochs", NET, [digits, "10", "512", "512"], 5),
    "clothes": ("photos of clothes, 1 epoch", cnn("clothes"), [real, "1"], 3),
    "speech": ("spoken digits, 5 epochs", cnn("speech"), [real, "5"], 3),
}

for key in sys.argv[1:] or JOBS:
    title, runners, job, rounds = JOBS[key]
    times, last = {k: [] for k in runners}, {}
    for _ in range(rounds):
        for k, (command, env) in runners.items():
            time.sleep(4)  # a hot laptop slows down
            out = subprocess.run(command + job, cwd=here, env={**os.environ, **env}, capture_output=True, text=True, encoding="utf-8", check=True).stdout
            line = re.search(r"ms=(\S+) (.*)", out)
            times[k].append(float(line[1]))
            last[k] = line[2]
    ours = statistics.median(times["Bloodnet"])
    print(f"\n{title}, median of {rounds}")
    for k, ms in times.items():
        print(f"  {k:26}{statistics.median(ms):9.1f} ms {statistics.median(ms) / ours:7.2f}x  ({min(ms):.0f}-{max(ms):.0f})  {last[k]}", flush=True)
