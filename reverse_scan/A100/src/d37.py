"""D37. JAX reverse-filter sensitivities. Run in a dedicated process.

python -u d37.py --out results         # GPU operator study
python -u d37.py --smoke --out tests   # separate CPU correctness test

FP32, synthetic paired fixtures. No optimizer, training, or dataset is timed.
The output is a value and four derivatives. x and g are time-major.
"""
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import jax
import jaxlib
import jax.numpy as j
from jax import lax


def coefficients(r):
    w = j.exp(r)
    return j.exp(-w), -j.expm1(-w) / w


def native(h0, x, r, m):
    a, d = coefficients(r)
    def advance(h, xt):
        h = a * h + d * xt[..., None]
        return h, (m * h).sum(-1)
    return lax.scan(advance, h0, x)


def hand(cache, cot):
    """Manually derived single reverse sweep. Local cotangents q and g are fixed."""
    h0, x, r, m = cache
    q, g = cot
    a, d = coefficients(r)
    ar, dr = -j.exp(r) * a, a - d
    def back(s, pair):
        adj, u, v, gr, gm = s
        xt, gt = (t[..., None] for t in pair)
        z, b = adj + m * gt, v + gt
        gr = gr + (xt * (dr * z + d * u)).sum(0)
        gm = gm + (xt * d * b).sum(0)
        return (a*z, a*u + ar*z, a*b, gr, gm), (d*z).sum(-1)
    z, p = j.zeros_like(h0), j.zeros_like(r)
    (adj, u, v, gr, gm), gx = lax.scan(back, (q, z, z, p, p), (x, g), reverse=True)
    return adj, gx, gr + (h0*u).sum(0), gm + (h0*v).sum(0)


def whole_jvp(cache, cot):
    """Differentiate the reverse filter itself. No analytic parameter derivatives.

    A block's scalar pairing is a sum of independent entries of an [H,K]
    matrix. Keep these axes while summing over time and batch. Each entry
    depends on just its own r and m, so two broadcast unit directions recover
    all parameter derivatives. The auxiliary outputs give h0 and x gradients.
    """
    h0, x, r, m = cache
    q, g = cot
    def pairing(rr, mm):
        a, d = coefficients(rr)
        def back(s, pair):
            adj, cost = s
            xt, gt = (t[..., None] for t in pair)
            z = adj + mm * gt
            contrib = d * z
            return (a*z, cost + (xt*contrib).sum(0)), contrib.sum(-1)
        (adj, cost), gx = lax.scan(back, (q, j.zeros_like(rr)), (x, g), reverse=True)
        return cost + (h0*adj).sum(0), (adj, gx)
    def direction(t):
        _, grad, aux = jax.jvp(pairing, (r, m),
                               (j.full_like(r, t[0]), j.full_like(m, t[1])), has_aux=True)
        return grad, aux
    grad, (adj, gx) = jax.vmap(direction, out_axes=(0, None))(j.eye(2, dtype=r.dtype))
    return adj, gx, grad[0], grad[1]


def step_jvp(cache, cot):
    """Secondary control. Same JVPs on one step with explicit tangent carries."""
    h0, x, r, m = cache
    q, g = cot
    unit, zero = j.ones_like(r), j.zeros_like(r)
    (a, d), (ar, dr) = jax.jvp(coefficients, (r,), (unit,))
    def back(s, pair):
        adj, u, v, gr, gm = s
        xt, gt = (t[..., None] for t in pair)
        def step(h, aa, dd, mm):
            z = h + mm * gt
            return aa * z, dd * z
        arg = (adj, a, d, m)
        (adj, contrib), (u, cr) = jax.jvp(step, arg, (u, ar, dr, zero))
        _, (v, cm) = jax.jvp(step, arg, (v, zero, zero, unit))
        return (adj, u, v, gr+(xt*cr).sum(0), gm+(xt*cm).sum(0)), contrib.sum(-1)
    z = j.zeros_like(h0)
    (adj, u, v, gr, gm), gx = lax.scan(back, (q, z, z, zero, zero), (x, g), reverse=True)
    return adj, gx, gr+(h0*u).sum(0), gm+(h0*v).sum(0)


def register(back):
    op = jax.custom_vjp(native)
    op.defvjp(lambda *args: (native(*args), args), back)
    return op


OPS = dict(ad=native, hand=register(hand), jvp=register(whole_jvp), jvp_step=register(step_jvp))


def job(op, C, args):
    def loss(h0, x, r, m, q, g):
        T, B, H = x.shape
        if T == C:
            h, y = op(h0, x, r, m)
        else:
            def block(h, xx):
                return op(h, xx, r, m)
            h, y = lax.scan(block, h0, x.reshape(T//C, C, B, H))
        return (g*y.reshape(x.shape)).sum() + (q*h).sum()
    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3))).lower(*args).compile()


def inputs(T, B, H, K, seed, dev):
    rng = np.random.default_rng(seed)
    def rand(*shape):
        return rng.standard_normal(shape).astype(np.float32)
    h, x, q, g = rand(B,H,K), rand(T,B,H), rand(B,H,K), rand(T,B,H)
    m = rand(H,K)
    m[:, 0] = 0.0
    r = np.tile(np.linspace(np.log(.05), np.log(2.5), K, dtype=np.float32), (H,1))
    return jax.block_until_ready(jax.device_put((h, x, r, m, q, g), dev))


def check(run, args, ref, dev):
    value, grad = jax.block_until_ready(run(*args))
    assert all(a.devices() == {dev} for a in (value, *grad))
    val, ref_grad = ref
    np.testing.assert_allclose(float(value), val, rtol=1e-4, atol=1e-4)
    err, sq, norm = {}, 0., 0.
    for key, a, b in zip(("h0", "x", "r", "m"), grad, ref_grad):
        diff = np.asarray(a, np.float64) - b
        SSE, SS = np.sum(diff**2), np.sum(b**2)
        sq += SSE
        norm += SS
        err["rel_"+key] = float(np.sqrt(SSE/max(SS, 1e-30)))
    err["rel"] = float(np.sqrt(sq/max(norm, 1e-30)))
    if not all(np.isfinite(v) and v <= 1e-4 for v in err.values()):
        raise ArithmeticError(err)
    return dict(value=float(value), **err)


def compiled_memory(run):
    stats = run.memory_analysis()
    def get(field):
        n = getattr(stats, field+"_in_bytes", None)
        return None if n is None else int(n)
    a, o, t, shared = map(get, ("argument_size", "output_size", "temp_size", "alias_size"))
    total = None if None in (a, o, t, shared) else a + o + t - shared
    return dict(compiled_argument_B=a, compiled_output_B=o, compiled_temp_B=t,
                compiled_alias_B=shared, compiled_total_B=total)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run(out, smoke):
    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    kind = "cpu" if smoke else "gpu"
    dev = jax.local_devices(backend=kind)[0]
    jax.config.update("jax_default_device", dev)
    if dev.platform != kind:
        raise RuntimeError(f"{kind} required")
    seed = 37
    out.mkdir(exist_ok=True, parents=True)
    name = "d37_smoke_" if smoke else "d37_"
    # T, C, B, H, K. Keep batch and width constant over the length sweep.
    shapes = [(17,17,2,7,8), (100,25,2,7,8)] if smoke else [
        (100,25,128,256,8), (100,100,128,256,8),
        *((T,C,8,64,8) for T in (100,400,1600) for C in (25,T))]
    counts = (1, 4) if smoke else (4, 24)
    info = dict(status="running", smoke=smoke, device=dev.device_kind, backend=dev.platform,
        python=platform.python_version(), jax=jax.__version__, jaxlib=jaxlib.__version__,
        numpy=np.__version__, seed=seed, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        shapes_TCBHK=shapes, methods=list(OPS), warmups_per_method=counts[0],
        measurements_per_method=counts[1], preallocate=os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"],
        design="FP32 synthetic value+gradient. q, g fixed, h0 nonzero, first mixing column zero. "
               "Every arm uses the same forward recurrence and block layout. "
               "One synchronized call per measurement, excluding compilation and transfers.",
        memory="Static JAX executable buffer estimates, not measured per-method peaks. "
               "Total = inputs + outputs + temporary - alias. Allocator peak is process-wide.",
        tolerance=1e-4)
    summary = out / (name+"summary.json")
    summary.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("D37", dev.device_kind, "JAX", jax.__version__, "shapes", len(shapes), flush=True)
    rows, raw = [], []
    for ix, (T, C, B, H, K) in enumerate(shapes):
        tag = dict(T=T, C=C, B=B, H=H, K=K)
        args = inputs(T,B,H,K,seed,dev)
        jobs = {arm:job(op,C,args) for arm, op in OPS.items()}
        value, grad = jax.block_until_ready(jobs["ad"](*args))
        ref = float(value), tuple(np.asarray(a, np.float64) for a in grad)
        del value, grad
        errors = {k:check(fn,args,ref,dev) for k,fn in jobs.items()}
        del ref
        times = {k:[] for k in OPS}
        for rep in range(-counts[0], counts[1]):
            # Balanced four-treatment Williams design, shifted across shapes.
            for pos, offset in enumerate((0,1,3,2)):
                k = tuple(OPS)[(ix + rep + offset) % 4]
                fn = jobs[k]
                start = time.perf_counter_ns()
                result = jax.block_until_ready(fn(*args))
                ms = (time.perf_counter_ns()-start) * 1e-6
                del result
                if rep >= 0:
                    times[k].append(ms)
                    raw.append(dict(**tag, method=k, rep=rep+1, position=pos+1, ms=ms))
        for k, fn in jobs.items():
            p25, med, p75 = np.percentile(times[k], [25,50,75])
            paired = 100*(1.-np.asarray(times["hand"])/np.asarray(times[k]))
            rows.append(dict(**tag, method=k, **errors[k], **compiled_memory(fn),
                median_ms=med, p25_ms=p25, p75_ms=p75,
                median_hand_gain_pct=float(np.median(paired)), hand_wins=int((paired>0).sum())))
        write_table(out/(name+"operators.csv"), rows)
        write_table(out/(name+"times.csv"), raw)
        print("D37", ix+1, "/", len(shapes), tag, "max_rel", max(e["rel"] for e in errors.values()),
              "median_ms", {k:round(float(np.median(v)),5) for k,v in times.items()}, flush=True)
        del jobs, args, fn
        jax.clear_caches()
    stats = dev.memory_stats() or {}
    info.update(status="complete", cases=len(rows), timings=len(raw),
                max_joint_error=max(r["rel"] for r in rows),
                process_allocator_peak_B=stats.get("peak_bytes_in_use"))
    summary.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("D37 COMPLETE", len(rows), "rows", len(raw), "timings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.out, a.smoke)
