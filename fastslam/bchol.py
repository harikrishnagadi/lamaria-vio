# bchol.py: blocked Cholesky for the GPU (torch MPS's linalg.cholesky is ~1000x slower than the hardware allows on n ~ 7000).
# Right-looking, block b: each diagonal block factored and inverted on the CPU in float64 (small), the panel and the trailing
# update as GPU matmuls. solve() uses the stored inverse diagonal blocks (forward/back substitution as block matvecs).
import torch, numpy as np


class BlockChol:
    def __init__(self, A, b=512):
        n = len(A); self.n, self.b, self.dev, self.dt = n, b, A.device, A.dtype
        A = A.clone(); self.L, self.Li = [], []
        for s in range(0, n, b):
            e = min(n, s + b)
            Lii = np.linalg.cholesky(A[s:e, s:e].cpu().double().numpy())        # raises LinAlgError if not positive definite
            Lii_inv = torch.as_tensor(np.linalg.inv(Lii), dtype=self.dt, device=self.dev)
            P = A[e:, s:e] @ Lii_inv.T                                           # panel: L21 = A21 L11^-T
            A[e:, e:] -= P @ P.T                                                 # trailing update
            self.L.append(P); self.Li.append(Lii_inv)
        self.starts = list(range(0, n, b))

    @classmethod
    def from_L(cls, L, b=512):
        """wrap a lower Cholesky factor (e.g. torch.linalg.cholesky's, fast on MPS) for block solves (its cholesky_solve is slow)"""
        self = cls.__new__(cls); n = len(L); self.n, self.b, self.dev, self.dt = n, b, L.device, L.dtype
        self.starts = list(range(0, n, b)); self.L, self.Li = [], []
        for s in self.starts:
            e = min(n, s + b)
            I = torch.eye(e - s, dtype=self.dt, device=self.dev)   # on the device: 0.4 ms vs 10 ms for a CPU float64 round trip
            self.Li.append(torch.linalg.solve_triangular(L[s:e, s:e], I, upper=False))
            self.L.append(L[e:, s:e])
        return self

    def solve(self, r):
        y = r.clone(); n, b = self.n, self.b
        for i, s in enumerate(self.starts):                                     # forward: L y = r
            e = min(n, s + b); y[s:e] = self.Li[i] @ y[s:e]
            y[e:] -= self.L[i] @ y[s:e]
        for i in reversed(range(len(self.starts))):                             # back: L^T x = y
            s = self.starts[i]; e = min(n, s + b)
            y[s:e] = self.Li[i].T @ (y[s:e] - self.L[i].T @ y[e:])
        return y


if __name__ == "__main__":   # check against numpy on a random SPD matrix, and time on the GPU vs torch's MPS cholesky
    import time
    n = 7215; rng = np.random.default_rng(0); M = rng.normal(size=(n, n)).astype(np.float32)
    A = torch.tensor(M @ M.T / n + np.eye(n, dtype=np.float32), device="mps"); r = torch.tensor(rng.normal(size=n).astype(np.float32), device="mps")
    for b in (256, 512, 1024):
        BlockChol(A, b); torch.mps.synchronize(); t0 = time.time(); F = BlockChol(A, b); x = F.solve(r); torch.mps.synchronize(); t = time.time() - t0
        res = (A @ x - r).norm() / r.norm()
        print(f"n={n} block {b}: factor+solve {t:.3f} s, relative residual {res.item():.1e}")
    t0 = time.time(); F = BlockChol.from_L(torch.linalg.cholesky(A)); x = F.solve(r); torch.mps.synchronize()
    print(f"torch mps cholesky + block solve: {time.time() - t0:.3f} s, relative residual {((A @ x - r).norm() / r.norm()).item():.1e}")
