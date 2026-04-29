import numpy as np


class Validators:
    @staticmethod
    def is_square_and_matching(A: np.ndarray, b: np.ndarray) -> bool:
        return A.shape[0] == A.shape[1] and A.shape[0] == len(b)

    @staticmethod
    def has_zero_on_diagonal(A: np.ndarray) -> bool:
        return np.any(np.diag(A) == 0)

    @staticmethod
    def is_diagonally_dominant(A: np.ndarray) -> bool:
        diagonal = np.abs(np.diag(A))
        sum_off_diagonal = np.sum(np.abs(A), axis=1) - diagonal
        return np.all(diagonal > sum_off_diagonal)

    @staticmethod
    def check_spectral_radius_gs(A: np.ndarray) -> float:
        D_L = np.tril(A)
        U = A - D_L
        try:
            T = -np.dot(np.linalg.inv(D_L), U)
            eigenvalues = np.linalg.eigvals(T)
            return float(np.max(np.abs(eigenvalues)))
        except np.linalg.LinAlgError:
            return 999.0

    @staticmethod
    def check_spectral_radius_richardson(A: np.ndarray, omega: float) -> float:
        I = np.eye(A.shape[0])
        T = I - omega * A
        eigenvalues = np.linalg.eigvals(T)
        return float(np.max(np.abs(eigenvalues)))