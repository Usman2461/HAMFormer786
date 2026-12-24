"""Stabilised sensor-only HAMFormer on PEMS04: check, train seeds 0-2, score.

Start with run.sh. Safe to stop and restart: every finished epoch is saved.
"""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
DATA = ROOT / "processed" / "pems04"
CONFIG = ROOT / "pems04_stable.yaml"
TAG = "hamformer_stable"
SEEDS = (0, 1, 2)
STEPS = (3, 6, 9, 12)
TARGET_SHA = "17b24f5e5dcb798be7a2ecde21e34039f2416b46da65ca0df7a5f516ab7172d6"


def say(*a):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *a, flush=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint():
    files = sorted([*CODE.rglob("*.py"), *CODE.rglob("*.yaml"), CONFIG,
                    ROOT / "recovery.py", DATA / "data.npz"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(file_sha(f).encode())
    return h.hexdigest()


# ---------------------------------------------------------------- scoring
def targets():
    flow = np.load(DATA / "data.npz", allow_pickle=False)["flow"]
    starts = np.load(DATA / "windows.npz", allow_pickle=False)["test"]
    y = flow[starts[:, None] + np.arange(12, 24)]
    sha = hashlib.sha256(np.asarray(y, dtype="<f4").tobytes()).hexdigest()
    if sha != TARGET_SHA:
        raise ValueError("Test targets differ from the original PEMS04 study")
    return y.astype(np.float64)


def metrics(p, y):
    nz, mp = y != 0, np.abs(y) > 0.5
    e = p[nz] - y[nz]
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                MAPE=float((np.abs(p[mp] - y[mp]) / np.abs(y[mp])).mean()))


def score_file(path, y):
    with np.load(path, allow_pickle=False) as z:
        p, t = z["pred"].astype(np.float64), z["true"]
    if p.shape != y.shape or not np.isfinite(p).all():
        raise ValueError(f"Bad forecasts in {path}")
    if not np.array_equal(np.asarray(t, "f4"), np.asarray(y, "f4")):
        raise ValueError(f"Targets in {path} do not match")
    out = {"all": metrics(p, y)}
    for s in STEPS:
        out[str(5 * s)] = metrics(p[:, s - 1], y[:, s - 1])
    return out


def baselines():
    rows = []
    for name in ("original_release", "adapgl", "adapstwt"):
        with open(ROOT / "baselines" / f"{name}.csv", newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["minutes"] == "all"]
    return rows


def report(y=None):
    done = {s: ROOT / "runs/pems04" / f"{TAG}_seed{s}" for s in SEEDS}
    done = {s: d for s, d in done.items() if (d / "complete.json").exists()}
    if not done:
        return
    y = targets() if y is None else y
    res = {s: score_file(d / "predictions.npz", y) for s, d in done.items()}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "by_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "minutes", "MAE", "MAPE", "RMSE"])
        for s, r in res.items():
            for m, v in r.items():
                w.writerow([s, m, v["MAE"], v["MAPE"], v["RMSE"]])
    stat = {m: {k: (float(np.mean([r[m][k] for r in res.values()])),
                    float(np.std([r[m][k] for r in res.values()])))
                for k in ("MAE", "MAPE", "RMSE")} for m in next(iter(res.values()))}
    L = [f"# Stabilised HAMFormer (sensor only) on PEMS04: {len(res)} of 3 seeds", ""]
    if len(res) < 3:
        L += ["**Incomplete.** Do not report these numbers yet.", ""]
    L += ["| Model | MAE | MAPE | RMSE |", "|---|---:|---:|---:|"]
    table = [("HAMFormer, stabilised", *[stat["all"][k] for k in ("MAE", "MAPE", "RMSE")])]
    for r in baselines():
        name = r["model"] + (", original" if r["model"].startswith("HAMFormer") else "")
        table.append((name, *[(float(r[k]), float(r[k + "_sd"] or 0))
                              for k in ("MAE", "MAPE", "RMSE")]))
    for t in sorted(table, key=lambda t: t[1][0]):
        L.append(f"| {t[0]} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in t[1:]) + " |")
    L += ["", "| Seed | MAE | MAPE | RMSE | Best epoch | Epochs | Largest gradient norm |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for s, d in done.items():
        h = json.loads((d / "history.json").read_text())
        b = json.loads((d / "report.json").read_text())["best"]["epoch"]
        g = max(r["max_grad_norm"] for r in h)
        v = res[s]["all"]
        L.append(f"| {s} | {v['MAE']:.3f} | {v['MAPE']:.3f} | {v['RMSE']:.3f} | {b} | {len(h)} | {g:.3g} |")
    L += ["", "| MAE by horizon | 15 min | 30 min | 45 min | 60 min |", "|---|---:|---:|---:|---:|",
          "| HAMFormer, stabilised | " + " | ".join(
              "{:.2f} ± {:.2f}".format(*stat[str(5 * s)]["MAE"]) for s in STEPS) + " |", ""]
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")
    say("Updated results/results.md")


# ---------------------------------------------------------------- torch side
def connect():
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(CODE), str(CODE / "scripts")]


def selftest():
    """The bounded scores stay bounded; the index form equals the dense form."""
    connect()
    import torch
    from hamformer.models.bwst import MultiScaleAttention as M
    torch.manual_seed(0)
    N, k = 40, 6
    mask = torch.rand(N, N).topk(k, dim=1).indices
    m = torch.zeros(N, N, dtype=torch.bool).scatter(1, mask, True)
    m.fill_diagonal_(True)                       # rows now differ in width
    H = torch.softmax(torch.randn(N, 3), 1)
    A = torch.rand(N, N, requires_grad=True)
    x = torch.randn(2, 3, N, 64)
    for qk in (False, True):
        dense = M(64, 4, 0.1, qk, False).eval()
        fast = M(64, 4, 0.1, qk, True).eval()
        with torch.no_grad():
            dense.graph_bias.fill_(0.7)
        fast.load_state_dict(dense.state_dict())
        grads = []
        for layer in (dense, fast):
            z = layer(x, H, m, A)
            g = torch.autograd.grad((z ** 2).sum(), [A, layer.q.weight, layer.graph_bias])
            grads.append((z.detach(), *g))
        for a, b in zip(*grads):
            if not torch.allclose(a, b, rtol=1e-3, atol=1e-4):
                raise RuntimeError(f"Index attention differs, qk_norm={qk}, "
                                   f"max {float((a - b).abs().max()):.3g}")
    layer = M(64, 4, 0.1, True, False).eval()
    q, key = layer._bound(1e6 * torch.randn(2, 4, N, 16), 1e6 * torch.randn(2, 4, N, 16))
    top = float((q @ key.transpose(-1, -2)).abs().max())
    if not top <= 10.01:
        raise RuntimeError(f"Scores are not bounded: {top}")
    say("Self-test passed")


def bench(ckpt):
    connect()
    import torch
    import train as cli
    cfg = cli.load_config(CONFIG)
    cfg["model"]["grad_checkpoint"] = ckpt
    cli.set_seed(0)
    cli.configure_backends()
    dev = torch.device("cuda")
    b = cli.load_bundle(str(DATA / "data.npz"), tuple(cfg["split_ratio"]), False)
    d = cfg["data"]
    batch = [t.to(dev) for t in next(iter(cli.make_loaders(
        b, d["t_history"], d["t_horizon"], d["batch_size"], 0, 1)["train"]))]
    model = cli.build_model(cfg, b, DATA, dev)
    model.train()
    model.hagl.requires_grad_(False)
    x, y, m, ti, _ = batch
    for i in range(14):
        if i == 4:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, ti)["pred"]
        ((out.float() - x[:, -1:, :, 0]) ** 2).mean().backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print("BENCH " + json.dumps(dict(sec=(time.time() - t0) / 10,
          gb=torch.cuda.max_memory_reserved() / 2 ** 30)), flush=True)


def train_worker(folder, key, *args):
    connect()
    import runpy
    import recovery
    recovery.setup(ROOT / "checkpoints" / folder, key)
    script = CODE / "scripts" / "train.py"
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name="__main__")


# ---------------------------------------------------------------- driver
def child(*args, capture=False):
    cmd = [sys.executable, "-B", "-u", str(ROOT / "run.py"), *map(str, args)]
    if capture:
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
        return r.stdout if r.returncode == 0 else ""
    subprocess.run(cmd, cwd=ROOT, check=True)


def choose_speed(env):
    path = ROOT / "speed.json"
    if path.exists():
        s = json.loads(path.read_text())
        if s["env"] == env:
            return s["grad_checkpoint"]
    got = {}
    for ck in (1, 0):
        line = [l for l in child("bench", ck, capture=True).splitlines() if l.startswith("BENCH ")]
        if line:
            got[ck] = json.loads(line[0][6:])
            say("With" if ck else "Without", "activation recomputation:",
                f"{got[ck]['sec']:.2f} s/batch, {got[ck]['gb']:.1f} GB")
    if 1 not in got:
        raise RuntimeError("The model does not run on this GPU. See the error above.")
    use = not (0 in got and got[0]["gb"] < 6.5 and got[0]["sec"] < got[1]["sec"])
    sec = got[1 if use else 0]["sec"]
    write_json(path, dict(env=env, grad_checkpoint=use, measured={str(k): v for k, v in got.items()}))
    say(f"Expect about {sec * 742 / 60 + 0.7:.0f} minutes per epoch")
    return use


def smoke(options, key):
    """Three tiny epochs through training, graph bank, refresh, export and scoring."""
    marker = ROOT / "checks" / "smoke_ok.json"
    if marker.exists() and json.loads(marker.read_text())["key"] == key:
        return
    for p in (ROOT / "checkpoints" / "smoke", ROOT / "checks" / "smoke"):
        shutil.rmtree(p, ignore_errors=True)
    say("Short end-to-end check, a few minutes")
    child("train", "smoke", key + time.strftime("%H%M%S"), "--config", CONFIG, "--data", DATA,
          "--out", ROOT / "checks" / "smoke", "--tag", "smoke", "--seed", 0, "--epochs", 3,
          "--set", "data.train_stride=200", *options)
    r = score_file(ROOT / "checks" / "smoke" / "predictions.npz", targets())
    say("End-to-end check passed. This is not a result.", {k: round(v, 2) for k, v in r["all"].items()})
    write_json(marker, dict(key=key))


def main():
    import torch
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise SystemExit("No CUDA GPU with bfloat16 found. Use WSL with newenv.")
    env = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    say(env)
    y = targets()
    child("selftest")
    ckpt = choose_speed(env)
    options = ["--set", "model.grad_checkpoint=" + ("true" if ckpt else "false")]
    base = hashlib.sha256(json.dumps([fingerprint(), options, env]).encode()).hexdigest()
    smoke(options, base)
    for s in SEEDS:
        tag = f"{TAG}_seed{s}"
        out = ROOT / "runs/pems04" / tag
        key = f"{base}-{s}"
        mark = out / "complete.json"
        if mark.exists():
            if json.loads(mark.read_text())["key"] != key:
                raise SystemExit(f"{tag} was made with different code or settings. Nothing changed.")
            say(tag, "already finished")
            continue
        say("Training or resuming", tag)
        child("train", tag, key, "--config", CONFIG, "--data", DATA, "--out", out,
              "--tag", TAG, "--seed", s, *options)
        r = score_file(out / "predictions.npz", y)
        write_json(mark, dict(key=key, sha256=file_sha(out / "predictions.npz")))
        say(tag, "finished", {k: round(v, 4) for k, v in r["all"].items()})
        report(y)
    report(y)
    say("ALL DONE. See results/results.md")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        main()
    elif a[0] == "selftest":
        selftest()
    elif a[0] == "bench":
        bench(a[1] == "1")
    elif a[0] == "train":
        train_worker(*a[1:])
    elif a[0] == "report":
        report()
