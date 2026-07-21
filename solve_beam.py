"""Solver 1D para viga de Euler: u'''' = q(x)

Implementação por diferenças finitas (stencil 5-pontos) com suporte
para impor condições de contorno de ordem 0/1 (u e u') ou 0/2 (u e u'').
Usa `scipy.sparse` para montar matriz pentadiagonal e `spsolve`.
"""
from typing import Callable, Optional, Tuple
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _evaluate_q(q, x: np.ndarray) -> np.ndarray:
    if callable(q):
        return q(x)
    q = np.asarray(q)
    if q.shape == x.shape:
        return q
    raise ValueError("q must be callable or array with same shape as x")


def _build_biLaplacian_matrix(n: int, h: float) -> sp.spmatrix:
    if n < 5:
        raise ValueError("Need at least 5 grid points for 5-point stencil")
    # Diagonals for stencil [1, -4, 6, -4, 1] at offsets -2,-1,0,1,2
    diag_m2 = np.ones(n - 2)
    diag_m1 = -4 * np.ones(n - 1)
    diag_0 = 6 * np.ones(n)
    diag_p1 = -4 * np.ones(n - 1)
    diag_p2 = np.ones(n - 2)
    diags = [diag_m2, diag_m1, diag_0, diag_p1, diag_p2]
    offsets = [-2, -1, 0, 1, 2]
    A = sp.diags(diags, offsets, shape=(n, n), format="lil")
    A = A / (h ** 4)
    return A.tocsr()


def _impose_dirichlet_row(A_lil: sp.lil_matrix, b: np.ndarray, row: int, value: float):
    A_lil.rows[row] = [row]
    A_lil.data[row] = [1.0]
    b[row] = value


def _impose_first_derivative_row(A_lil: sp.lil_matrix, b: np.ndarray, row: int, h: float, side: str, value: float):
    # One-sided first derivative approximation of order O(h^2):
    # left (row=0): (-3 u0 + 4 u1 - u2) / (2h) = value
    # right (row=n-1): (3 uN - 4 uN-1 + uN-2) / (2h) = value
    n = A_lil.shape[0]
    if side == 'left':
        coeffs = {0: -3.0 / (2 * h), 1: 4.0 / (2 * h), 2: -1.0 / (2 * h)}
    else:
        coeffs = {n - 1: 3.0 / (2 * h), n - 2: -4.0 / (2 * h), n - 3: 1.0 / (2 * h)}
    A_lil.rows[row] = list(coeffs.keys())
    A_lil.data[row] = list(coeffs.values())
    b[row] = value


def _impose_second_derivative_row(A_lil: sp.lil_matrix, b: np.ndarray, row: int, h: float, side: str, value: float):
    # One-sided second derivative of order O(h^2):
    # left (row=0): (2 u0 -5 u1 +4 u2 - u3)/h^2 = value
    # right analogous
    n = A_lil.shape[0]
    if side == 'left':
        coeffs = {0: 2.0 / (h * h), 1: -5.0 / (h * h), 2: 4.0 / (h * h), 3: -1.0 / (h * h)}
    else:
        coeffs = {n - 1: 2.0 / (h * h), n - 2: -5.0 / (h * h), n - 3: 4.0 / (h * h), n - 4: -1.0 / (h * h)}
    A_lil.rows[row] = list(coeffs.keys())
    A_lil.data[row] = list(coeffs.values())
    b[row] = value


def solve_beam_fd(x: np.ndarray,
                  q,
                  bc: Optional[dict] = None,
                  solver: str = 'direct') -> Tuple[np.ndarray, Optional[sp.spmatrix]]:
    """Resolve u'''' = q em grade `x`.

    Args:
        x: 1D array com coordenadas uniformes.
        q: função q(x) ou array com valores em `x`.
        bc: dicionário opcional com chaves 'left' e 'right'. Cada chave é tupla:
            - if bc_mode == 'values' -> (u, u_prime) (impoe u e u')
            - if bc_mode == 'simply_supported' -> (u, u_second) (impoe u e u'')
            Se não fornecido, assume todas zeros (engastado com zeros).
        solver: 'direct' (spsolve) ou 'cg' (iterativo - requere matrix-free no momento usa spsolve fallback)

    Returns:
        u: solução no grid x
        A: matriz esparsa (se construída)
    """
    x = np.asarray(x)
    n = x.size
    if n < 5:
        raise ValueError("Need at least 5 points")
    h = x[1] - x[0]
    if not np.allclose(np.diff(x), h):
        raise ValueError("x must be uniform grid")

    f = _evaluate_q(q, x)
    A = _build_biLaplacian_matrix(n, h).tolil()
    b = f.copy()

    # Default BCs: zeros (clamped)
    if bc is None:
        bc = {'left': (0.0, 0.0), 'right': (0.0, 0.0), 'mode': 'clamped'}

    mode = bc.get('mode', 'clamped')
    left = bc.get('left', (0.0, 0.0))
    right = bc.get('right', (0.0, 0.0))

    # Impose BCs by replacing rows (strong imposition)
    # Left boundary
    _impose_dirichlet_row(A, b, 0, left[0])
    if mode == 'clamped' or mode == 'values':
        # impose first derivative
        _impose_first_derivative_row(A, b, 1, h, 'left', left[1])
    elif mode == 'simply_supported':
        _impose_second_derivative_row(A, b, 1, h, 'left', left[1])
    else:
        raise ValueError(f"Unknown bc mode: {mode}")

    # Right boundary
    _impose_dirichlet_row(A, b, n - 1, right[0])
    if mode == 'clamped' or mode == 'values':
        _impose_first_derivative_row(A, b, n - 2, h, 'right', right[1])
    elif mode == 'simply_supported':
        _impose_second_derivative_row(A, b, n - 2, h, 'right', right[1])

    A = A.tocsr()

    if solver == 'direct':
        u = spla.spsolve(A, b)
    else:
        # fallback to direct for now; iterative matrix-free could be added
        u = spla.spsolve(A, b)

    return u, A


if __name__ == '__main__':
    # small demo
    import matplotlib.pyplot as plt

    L = 1.0
    n = 201
    x = np.linspace(0, L, n)
    # manufactured: u = x^4 -> u'''' = 24
    def q_const(x):
        return 24.0 * np.ones_like(x)

    # impose BCs consistent with u = x^4 on [0,1]
    bc = {'mode': 'values', 'left': (0.0, 0.0), 'right': (1.0, 4.0)}
    u, A = solve_beam_fd(x, q_const, bc=bc)
    plt.plot(x, u, label='numerical')
    plt.plot(x, x ** 4, '--', label='analytical')
    plt.legend()
    plt.show()
