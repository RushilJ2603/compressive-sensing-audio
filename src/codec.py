import numpy as np
from scipy import fft
import cvxpy as cp

class CompressiveSensingCodec:
    """Compressive Sensing codec using DCT sparsity and l1-minimization recovery."""

    def __init__(self, N=256, m=64):
        self.N = N
        self.m = m
        self.sensing_matrix = np.random.randn(m, N) / np.sqrt(m)

    def compress(self, frame):
        """Transform to DCT domain and apply sensing matrix."""
        sparse_coeffs = fft.dct(frame, norm='ortho')
        return self.sensing_matrix @ sparse_coeffs

    def recover(self, compressed):
        """Recover signal via l1-minimization (Basis Pursuit) and inverse DCT."""
        x = cp.Variable(self.N)
        objective = cp.Minimize(cp.norm(x, 1))
        constraints = [self.sensing_matrix @ x == compressed]
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.SCS, verbose=False)

        recovered_coeffs = np.array(x.value).flatten()
        return fft.idct(recovered_coeffs, norm='ortho')