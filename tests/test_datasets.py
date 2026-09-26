"""Contract and behaviour tests for the built-in datasets and legacy facades."""

import numpy as np
import pytest

from MFCL.config import get_config
from MFCL.data import (
    DATA_ROOT,
    Dataset,
    available_datasets,
    create_dataset,
    generate_data,
    get_data,
    get_data_Darcy,
    get_data_Heat,
    get_data_ODE,
    get_data_ODE_spl,
    get_data_burgers,
    get_data_hydraulic_fracture,
    get_test_data,
)

ODE_DIR = DATA_ROOT / "mf_data_ode_new"
DARCY_DIR = DATA_ROOT / "data_darcy_ss_tx"
HEAT_DIR = DATA_ROOT / "heat_MF_data"
BURGERS_DIR = DATA_ROOT / "burgers_MF_data"
HF_DIR = DATA_ROOT / "hydraulic_fracture"

BUILTINS = {
    "burgers",
    "darcy",
    "heat",
    "hydraulic_fracture",
    "simple_ode",
    "simple_ode_spl",
    "synthetic_regression",
}

requires_ode = pytest.mark.skipif(
    not (ODE_DIR / "New_GRF_Euler_lf_0_1_Npts_5.npz").exists(),
    reason="data/processed/mf_data_ode_new is not available")
requires_darcy = pytest.mark.skipif(
    not (DARCY_DIR / "k_fields_3_100_001_005_01.npz").exists(),
    reason="data/processed/data_darcy_ss_tx is not available")
requires_heat = pytest.mark.skipif(
    not (HEAT_DIR / "2D_heat_eq_alpha_Dirichlet.npy").exists(),
    reason="data/processed/heat_MF_data is not available")
requires_burgers = pytest.mark.skipif(
    not (BURGERS_DIR / "burgers_initial_conditions.npz").exists(),
    reason="data/processed/burgers_MF_data is not available")
requires_hf = pytest.mark.skipif(
    not (HF_DIR / "PERM_296.npy").exists(),
    reason="data/processed/hydraulic_fracture is not available")


def assert_contract(data, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Check the ((branch, trunk), y) contract and return (branch, y)."""
    (branch, trunk), y = data
    branch = np.asarray(branch)
    y = np.asarray(y)
    assert branch.ndim == 2, f"branch must be 2-D, got {branch.shape}"
    assert branch.shape[0] == n_rows, f"expected {n_rows} rows, got {branch}"
    assert y.shape[0] == n_rows, f"expected {n_rows} rows, got {y.shape}"
    assert y.ndim in (1, 2), f"y must be 1-D or 2-D, got {y.shape}"
    assert np.isfinite(branch).all(), "branch has non-finite values"
    assert np.isfinite(np.asarray(trunk)).all(), "trunk has non-finite values"
    assert np.isfinite(y).all(), "y has non-finite values"
    return branch, y


def rows_are_unique(*arrays: np.ndarray) -> bool:
    """True when no row appears twice (within or across the arrays)."""
    seen: set[bytes] = set()
    for array in arrays:
        array = np.ascontiguousarray(np.asarray(array))
        for row in array.view(np.uint8).reshape(array.shape[0], -1):
            key = row.tobytes()
            if key in seen:
                return False
            seen.add(key)
    return True


class TestRegistry:
    def test_builtin_datasets_are_registered(self):
        assert BUILTINS.issubset(set(available_datasets()))

    def test_create_dataset_from_legacy_config(self):
        config = get_config(
            configPath=None,
            configDict={
                "model": {"hidden_dim": 20, "output_dim": 1, "layers": 3},
                "training": {"seed": 42, "state": None,
                             "scaler": "minmax_0_1"},
                "curriculum": {"dm_type": "one_pass",
                               "ts_type": "predefined"},
                "dataset": {"type": "simple_ode", "noise_levels": [1, 2],
                            "num_samples": 10},
                "log": {"save_dir": "results/", "log_interval": 100},
                "case": {"name": "default"},
            },
        )
        instance = create_dataset(config)
        assert instance.noise_levels == [1, 2]
        assert instance.num_samples == [10, 10]  # int broadcast per level
        assert instance.options == {}


class TestFacadeContract:
    """Every legacy entry point honours the data contract."""

    @pytest.mark.parametrize(
        "name,level,num_samples",
        [
            pytest.param("simple_ode", 1, 20, marks=requires_ode),
            pytest.param("simple_ode", 4, 20, marks=requires_ode),
            pytest.param("darcy", 1, 20, marks=requires_darcy),
            pytest.param("darcy", 3, 20, marks=requires_darcy),
            pytest.param("heat", 1, 5, marks=requires_heat),
            pytest.param("heat", 2, 5, marks=requires_heat),
            pytest.param("burgers", 3, 20, marks=requires_burgers),
            pytest.param("hydraulic_fracture", 1, 20, marks=requires_hf),
            pytest.param("hydraulic_fracture", 2, 20, marks=requires_hf),
            pytest.param("synthetic_regression", 1, 10),
            pytest.param("synthetic_regression", 3, 10),
        ],
    )
    def test_train_contract(self, name, level, num_samples):
        assert_contract(get_data(name, level, num_samples), num_samples)

    @pytest.mark.parametrize(
        "level,num_samples",
        [(1, 10), (2, 8), (3, 6)],
    )
    @requires_ode
    def test_ode_positional_split_is_disjoint(self, level, num_samples):
        file_name = {1: "New_GRF_Euler_lf_0_1_Npts_5.npz",
                     2: "New_GRF_Euler_lf_0_1_Npts_10.npz",
                     3: "New_GRF_Euler_lf_0_1_Npts_50.npz"}[level]
        with np.load(ODE_DIR / file_name) as raw:
            s_train, u_train = raw["S_samples"][:num_samples], \
                raw["U_sol"][:num_samples]
            s_test, u_test = raw["S_samples"][num_samples:], \
                raw["U_sol"][num_samples:]

        (train_branch, _), train_y = get_data_ODE(level, num_samples)
        (test_branch, _), test_y = get_data_ODE(level, num_samples, test=True)

        np.testing.assert_allclose(np.asarray(train_branch), s_train)
        np.testing.assert_allclose(np.asarray(train_y), u_train)
        np.testing.assert_allclose(np.asarray(test_branch), s_test)
        np.testing.assert_allclose(np.asarray(test_y), u_test)
        assert rows_are_unique(train_branch, test_branch)

    @requires_ode
    def test_ode_spl_returns_a_real_tuple(self):
        (train_branch, trunk), train_y = get_data_ODE_spl(1, 10)
        (test_branch, _), test_y = get_data_ODE_spl(1, 10, test=True)
        assert_contract(((train_branch, trunk), train_y), 10)
        assert_contract(((test_branch, trunk), test_y), 10)
        assert not np.array_equal(np.asarray(train_branch),
                                  np.asarray(test_branch))
        with np.load(ODE_DIR / "New_GRF_Euler_lf_0_1_Npts_100_SPL_train.npz") \
                as raw:
            np.testing.assert_allclose(
                np.asarray(train_branch), raw["S_samples"][:10])

    @requires_ode
    def test_get_test_data_returns_ode_dict(self):
        # legacy semantics: `num_samples` is the *training* count and the
        # test partition is the remainder of the file.
        payload = get_test_data(1, 10)
        assert set(payload) == {"x", "y"}
        branch, trunk = payload["x"]
        assert np.asarray(branch).shape[0] == 1000 - 10
        assert np.asarray(payload["y"]).shape[0] == 1000 - 10
        assert np.asarray(trunk).ndim == 2

    @requires_darcy
    @pytest.mark.parametrize("level", [1, 2, 3])
    def test_darcy_split_is_disjoint(self, level):
        train, _ = get_data_Darcy(level, 20)
        test, _ = get_data_Darcy(level, 20, test=True)
        assert rows_are_unique(np.asarray(train[0]), np.asarray(test[0]))

    @requires_heat
    @pytest.mark.parametrize("level,n_trunk", [(1, 10000), (2, 40000)])
    def test_heat_grid_per_level(self, level, n_trunk):
        (branch, trunk), y = get_data_Heat(level, 5)
        assert np.asarray(branch).shape == (5, 1)
        assert np.asarray(trunk).shape == (n_trunk, 3)
        assert np.asarray(y).shape == (5, n_trunk)

    @requires_heat
    def test_heat_sample_axis_is_not_clipped(self):
        # Regression test: the old loader strided the *sample* axis
        # (200 -> 20) and then indexed it with ids up to 199, silently
        # clipping them — duplicating rows and misaligning branch and y.
        train_branch, _ = get_data_Heat(1, 50)[0]
        test_branch, _ = get_data_Heat(1, 50, test=True)[0]
        train_branch = np.asarray(train_branch)
        test_branch = np.asarray(test_branch)
        assert train_branch.shape == (50, 1)
        assert test_branch.shape == (150, 1)
        assert rows_are_unique(train_branch, test_branch)

    @requires_burgers
    @pytest.mark.parametrize("level,grid", [(1, 16), (3, 64)])
    def test_burgers_levels_accept_grid_values(self, level, grid):
        n, gt = 15, 16
        (branch, trunk), y = get_data_burgers(level, n, Gt=gt)
        assert np.asarray(branch).shape == (n, gt)
        assert np.asarray(trunk).shape == (10 * gt, 2)
        assert np.asarray(y).shape == (n, 10 * gt)
        # same data whatever the level alias is used
        (branch_grid, _), y_grid = get_data_burgers(grid, n, Gt=gt)
        np.testing.assert_allclose(np.asarray(branch), np.asarray(branch_grid))
        np.testing.assert_allclose(np.asarray(y), np.asarray(y_grid))

    @requires_burgers
    def test_burgers_split_is_disjoint(self):
        train_branch, _ = get_data_burgers(3, 20)[0]
        test_branch, _ = get_data_burgers(3, 20, test=True)[0]
        assert rows_are_unique(np.asarray(train_branch),
                               np.asarray(test_branch))

    @requires_burgers
    def test_burgers_rejects_working_grid_above_level(self):
        with pytest.raises(Exception, match="Gt must be <="):
            get_data_burgers(1, 10, Gt=64)

    @requires_hf
    def test_fracture_levels_have_the_documented_sizes(self):
        # level 1 drops 4 corrupted rows -> 296 usable samples
        assert np.load(HF_DIR / "PERM_296.npy").shape[0] - 4 == 296
        # level 2 drops 1 row -> 149 usable samples (the legacy loader
        # declared 150 and could index out of range)
        assert np.load(HF_DIR / "PERM_150.npy").shape[0] - 1 == 149

        k_data = np.delete(np.load(HF_DIR / "PERM_150.npy"), [0], axis=0)
        f_data = np.delete(np.load(HF_DIR / "FLOW_150.npy"), [0], axis=0)
        train_idx, test_idx = Dataset.train_test_indices(149, 20)

        train_branch = np.asarray(get_data_hydraulic_fracture(2, 20)[0][0])
        test_branch = np.asarray(
            get_data_hydraulic_fracture(2, 20, test=True)[0][0])
        assert train_branch.shape == (20, 11)
        assert test_branch.shape == (149 - 20, 11)
        # rows come exactly from the disjoint index sets
        np.testing.assert_allclose(
            train_branch, np.concatenate(
                [k_data[train_idx], f_data[train_idx]], axis=-1))
        np.testing.assert_allclose(
            test_branch, np.concatenate(
                [k_data[test_idx], f_data[test_idx]], axis=-1))

    @requires_hf
    def test_fracture_trunk_is_thresholded_and_normalised(self):
        (branch, trunk), y = get_data_hydraulic_fracture(1, 10, threshold=10.0)
        trunk = np.asarray(trunk)
        assert trunk[:, 0].max() <= 1.0 + 1e-9
        assert 0.0 <= trunk[:, 1].min() and trunk[:, 1].max() <= 1.0 + 1e-9
        assert np.asarray(y).shape[1] == trunk.shape[0]
        assert np.asarray(branch).shape == (10, 11)


class TestNumSamplesSemantics:
    """The legacy list indexing rules are preserved."""

    @requires_ode
    def test_ode_indexes_the_list_by_level(self):
        levels = [10, 20, 30, 40]
        assert get_data_ODE(1, levels)[0][0].shape[0] == 10
        assert get_data_ODE(4, levels)[0][0].shape[0] == 40

    @requires_burgers
    @pytest.mark.parametrize("level,ordinal", [(1, 0), (16, 0),
                                               (3, 2), (64, 2)])
    def test_burgers_uses_ordinal_indexing(self, level, ordinal):
        levels = [5, 6, 7, 8, 9, 10, 11]
        branch, _ = get_data_burgers(level, levels, Gt=16)[0]
        assert np.asarray(branch).shape[0] == levels[ordinal]

    def test_generate_data_int_and_list(self):
        x, y = generate_data(1, 12)
        assert np.asarray(x).shape == (12, 1)
        assert np.asarray(y).shape == (12, 1)
        # level 0 with a list picks the last entry (historical rule)
        x, y = generate_data(0, [4, 5, 6])
        assert np.asarray(x).shape[0] == 6

    def test_generate_data_is_noise_controlled(self):
        x0, y0 = generate_data(0, 40)
        np.testing.assert_allclose(
            np.asarray(y0), np.sin(2 * np.pi * np.asarray(x0)), atol=1e-6)

        residual_stds = []
        for level in (1, 2, 3):
            x, y = generate_data(level, 60)
            residual = np.asarray(y) - np.sin(2 * np.pi * np.asarray(x))
            residual_stds.append(float(np.std(residual)))
        # sigma 0.1 > 0.01 > 0.001
        assert residual_stds[0] > residual_stds[1] > residual_stds[2]

    @requires_darcy
    def test_facade_forwards_scalar_samples_to_every_level(self):
        assert get_data_Darcy(1, 13)[0][0].shape[0] == 13
        assert get_data_Darcy(3, 13, test=True)[0][0].shape[0] == 100 - 13
