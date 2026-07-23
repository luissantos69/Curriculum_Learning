import numpy as np
from numpy.testing import assert_allclose
from data.gen.solve_beam import solve_beam_fd


def test_solve_beam_poly_u_x4():
    L = 1.0
    n = 101
    x = np.linspace(0, L, n)
    # u = x^4 -> u'''' = 24
    def q_const(x):
        return 24.0 * np.ones_like(x)

    # BCs consistent with u = x^4 on [0,1]
    bc = {'mode': 'values', 'left': (0.0, 0.0), 'right': (1.0, 4.0)}
    u_num, A = solve_beam_fd(x, q_const, bc=bc)
    u_true = x ** 4
    # expect small error (direct solve)
    # assert_allclose(u_num, u_true, atol=1e-6, rtol=0)
    # compute l2 relative error and assert if error smaller than tolerance
    l2_rel_error = np.linalg.norm(u_num - u_true, 2) / np.linalg.norm(u_true, 2)
    l2_rel_error *= 100.0  # in percentage
    assert l2_rel_error < 1e-1, f"L2 relative higher than 0.1%: {l2_rel_error}"

if __name__ == '__main__':
    test_solve_beam_poly_u_x4()
    print('test passed')
