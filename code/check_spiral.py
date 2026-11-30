import numpy as np
rng = np.random.default_rng(1)
H = np.pi; R = 1/np.cosh(H); C = 1/np.tanh(H)
def phi(th, wrap=True):
    th = np.mod(th, 2*np.pi) if wrap else th
    return np.where(th <= 1.5*np.pi, th, 3*np.pi - th)
def w(th, wrap=True): p = phi(th, wrap); return np.stack([np.cos(p), np.sin(p)], -1)
def F(x):  # half-segment vector a with F(x)=[-a,a]
    r = np.linalg.norm(x, axis=-1); th = np.arctan2(x[...,1], x[...,0])
    return r[...,None]*w(th)
def dH(a, b):  # Hausdorff distance of centred segments [-a,a],[-b,b]
    return np.minimum(np.linalg.norm(a-b, axis=-1), np.linalg.norm(a+b, axis=-1))
# 1) Hausdorff 1-Lipschitz on the unit disk (random pairs, near pairs, across the cut ray)
worst = 0
for scale in (1.0, 0.1, 0.01, 1e-4):
    x = rng.uniform(-1, 1, (400000, 2)); x = x[np.linalg.norm(x, axis=1) <= 1]
    y = x + scale*rng.normal(size=x.shape); y = y[:len(x)]
    ok = np.linalg.norm(y, axis=1) <= 1; x, y = x[ok], y[ok]
    q = dH(F(x), F(y))/np.linalg.norm(x-y, axis=1); worst = max(worst, q.max())
print("max d_H(F(x),F(y))/|x-y| =", worst)
# 2) energy minimiser on the loop by finite elements, boundary b(-H)=a, b(H)=-a
for alpha in (1.0, 0.5, 0.2):
    for n in (2000, 8000):
        t = np.linspace(-H, H, n+1); h = t[1]-t[0]
        # output energy int(b'^2 + b^2); input energy int |gamma'|^2
        m = n-1; A = np.zeros((m, m)); rhs = np.zeros(m)
        main = 2/h + 2*h/3; off = -1/h + h/6
        A[np.arange(m), np.arange(m)] = main; A[np.arange(m-1), np.arange(1, m)] = off; A[np.arange(1, m), np.arange(m-1)] = off
        rhs[0] -= off*alpha; rhs[-1] -= off*(-alpha)
        b = np.concatenate([[alpha], np.linalg.solve(A, rhs), [-alpha]])
        db = np.diff(b)/h; bm = (b[1:]+b[:-1])/2
        Eout = np.sum(db**2 + (b[1:]**2 + b[1:]*b[:-1] + b[:-1]**2)/3)*h
        g = R*np.cosh(t)[:, None]*np.stack([np.cos(t+H), np.sin(t+H)], -1)
        S = b[:, None]*w(t+H, wrap=False)
        Ein = np.sum(np.linalg.norm(np.diff(g, axis=0), axis=1)**2)/h
        ratio = np.sqrt(Eout/Ein)
        # direct pointwise Lipschitz ratio of the discrete selection along the loop, and fibre check
        loc = np.linalg.norm(np.diff(S, axis=0), axis=1)/np.linalg.norm(np.diff(g, axis=0), axis=1)
        fib = np.max(np.abs(b) - R*np.cosh(t))
        print(f"alpha={alpha} n={n}: sqrt(Eout/Ein)={ratio:.12f} target {alpha*C:.12f}  max local ratio {loc.max():.9f}  fibre excess {fib:.2e}")
print("coth(pi) =", C, " 1/(1-e^-pi) =", 1/(1-np.exp(-np.pi)))
