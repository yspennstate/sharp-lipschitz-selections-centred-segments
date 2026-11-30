"""Transport check for the upper bound.

Along a loop x(s) (arclength s) winding once around a zero fibre z, with half-length a(s)
(1-Lipschitz, a <= |x - z|), integrate  t' = -sqrt(1 - (t/a)^2 (1 - a'^2))  from t = a/k.
The proof claims t reaches -a/k before the loop closes whenever k >= coth(pi).
On the sharp loop (a = |x|, x = R cosh u e^{i(u+pi)}) it should reach exactly at the end
for k = coth(pi), and fail for k slightly smaller.
"""
import numpy as np

rng = np.random.default_rng(7)
H = np.pi
C = 1 / np.tanh(H)


def run(x, a, k):
    ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(ds)])
    adot = np.gradient(a, s)
    t = a[0] / k
    for i in range(len(s) - 1):
        h = s[i + 1] - s[i]
        def f(tt, j):
            q = np.clip(tt / a[j], -1 / k, 1 / k)
            return -np.sqrt(max(0.0, 1 - q * q * (1 - adot[j] ** 2)))
        # Heun step
        k1 = f(t, i); k2 = f(t + h * k1, i + 1)
        t = t + h * (k1 + k2) / 2
        if t <= -a[i + 1] / k:
            return s[i + 1] / s[-1]
    return 1 + (t * k / a[-1] + 1)  # >1 means not reached; excess = how far short (in units of t*k/a)


# sharp loop
n = 400000
u = np.linspace(-H, H, n + 1)
R = 1 / np.cosh(H)
x = (R * np.cosh(u))[:, None] * np.stack([np.cos(u + H), np.sin(u + H)], -1)
a = np.linalg.norm(x, axis=1)
for kk in (C * (1 - 1e-3), C, C * (1 + 1e-3)):
    fr = run(x, a, kk)
    if fr > 1:
        print(f"sharp loop k/coth(pi)={kk / C:.4f}: not crossed; at the end t*k/a = {fr - 2:.10f} (the barrier is -1)")
    else:
        print(f"sharp loop k/coth(pi)={kk / C:.4f}: reached at fraction {fr:.6f}")

# random loops winding once around z = 0, a = c * |x| with c in (0, 1]
worst = 0
fails = 0
for trial in range(300):
    m = rng.integers(1, 6)
    th = np.linspace(0, 2 * np.pi, 20001)
    r = np.ones_like(th)
    for j in range(1, m + 1):
        r += rng.uniform(-0.6, 0.6) / j * np.cos(j * th + rng.uniform(0, 2 * np.pi))
    r = np.maximum(r, 0.05)
    rot = rng.uniform(0, 2 * np.pi)
    x = r[:, None] * np.stack([np.cos(th + rot), np.sin(th + rot)], -1)
    c = rng.choice([1.0, rng.uniform(0.3, 1.0)])
    a = c * np.linalg.norm(x, axis=1)
    fr = run(x, a, C)
    worst = max(worst, fr)
    fails += fr > 1
print(f"random loops: 300 trials, failures {fails}, latest reach fraction {worst:.4f}")
