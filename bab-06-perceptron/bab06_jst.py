"""Bab 6: JST 2-2-1 sigmoid untuk XOR."""
import numpy as np


def sig(z):
    return 1 / (1 + np.exp(-z))


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([0, 1, 1, 0], float)
W = np.array([[0.5, 0.4], [0.3, 0.6]])  # ke h1, h2
b = np.array([-0.2, -0.4])
v, c, eta = np.array([0.7, -0.5]), 0.1, 0.5


def langkah(x, t, cetak=False):
    global W, b, v, c
    h = sig(W @ x + b)                 # maju
    o = sig(v @ h + c)
    d_o = (o - t) * o * (1 - o)        # mundur
    d_h = d_o * v * h * (1 - h)
    if cetak:
        print("h =", h.round(4), " o =", round(o, 4))
        print("d_o =", round(d_o, 4),
              " d_h =", d_h.round(4))
    v = v - eta * d_o * h
    c = c - eta * d_o
    W = W - eta * np.outer(d_h, x)
    b = b - eta * d_h


langkah(X[2], y[2], cetak=True)       # x = (1, 0)
print("v baru =", v.round(4),
      " c baru =", round(c, 4))
print("W baru =", W.round(4).tolist())

for ep in range(5000):
    for x, t in zip(X, y):
        langkah(x, t)
o = sig(sig(X @ W.T + b) @ v + c)
print("\nsetelah 5000 epoch:", o.round(3))
print("tebakan XOR       :", (o > 0.5).astype(int))
