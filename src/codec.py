import numpy as np
import scipy.fft as fft
import cvxpy as cp

class CompressiveSensingCodec:
    def __init__(self, N=256, m=64):
        """
        Initializes the CS Codec.
        :param N: Frame length (default 256 as per paper)
        :param m: Number of measurements (determines compression ratio)
        """
        self.N = N
        self.m = m
        # Generate the sensing matrix once per codec instantiation
        self.Psi = np.random.randn(self.m, self.N) / np.sqrt(self.m)
        
    def compress(self, frame):
        """Transforms to sparse domain and applies sensing matrix."""
        # Ensure frame is exactly N length
        if len(frame) != self.N:
            frame = np.pad(frame, (0, self.N - len(frame)), 'constant')
            
        # Transform to sparse domain (DCT)
        sparse_a = fft.dct(frame, norm='ortho')
        
        # Compress
        A_comp = self.Psi @ sparse_a
        return A_comp

    def recover(self, A_comp):
        """Recovers the frame using l1-minimization (Basis Pursuit)."""
        x = cp.Variable(self.N)
        objective = cp.Minimize(cp.norm1(x))
        constraints = [self.Psi @ x == A_comp]
        
        prob = cp.Problem(objective, constraints)
        # SCS solver is highly optimized for this type of convex problem
        prob.solve(solver=cp.SCS, verbose=False)
        
        # Inverse transform
        recovered_frame = fft.idct(x.value, norm='ortho')
        return recovered_frame