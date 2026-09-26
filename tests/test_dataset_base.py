import numpy as np
import pytest

from MFCL.config import get_config
from MFCL.data import (
    DataError,
    Dataset,
    available_datasets,
    create_dataset,
    get_dataset_class,
    register_dataset,
)
from MFCL.data import registry as registry_module


class ToyDataset(Dataset):
    """Minimal concrete dataset used to exercise the base class."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = []

    def get_data_problem(self, level, num_samples, test):
        self.calls.append((level, num_samples, test))
        x = np.full((num_samples, 2), float(level))
        xt = np.linspace(0.0, 1.0, 4).reshape(-1, 1)
        y = np.zeros((num_samples, 4))
        return (x, xt), y


class BrokenDataset(Dataset):
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def get_data_problem(self, level, num_samples, test):
        x = np.zeros((num_samples, 2))
        xt = np.zeros((3, 1))
        y = np.zeros((num_samples, 3))
        if self.mode == "not_tuple":
            return x, y
        if self.mode == "inputs_not_pair":
            return (x, xt, y), y
        if self.mode == "y_row_mismatch":
            return (x, xt), np.zeros((num_samples + 1, 3))
        if self.mode == "x_not_2d":
            return ((np.zeros(num_samples), xt),), y
        if self.mode == "y_not_2d":
            return (x, xt), np.zeros((num_samples, 3, 2))
        if self.mode == "empty":
            return ((np.zeros((0, 2)), xt), np.zeros((0, 3)))
        raise AssertionError(self.mode)


@pytest.fixture
def clean_registry():
    backup = dict(registry_module._REGISTRY)
    registry_module._REGISTRY.clear()
    yield registry_module
    registry_module._REGISTRY.clear()
    registry_module._REGISTRY.update(backup)


@pytest.fixture
def toy():
    return ToyDataset(noise_levels=[1, 2, 3], num_samples=[5, 4, 3])


def make_config(type_name="toy", noise_levels=(1, 2), num_samples=(3, 4),
                options=None):
    return get_config(configPath=None, configDict={
        "model": {"hidden_dim": 4, "output_dim": 1, "layers": 1},
        "training": {"num_epochs": 1},
        "curriculum": {},
        "dataset": {
            "type": type_name,
            "noise_levels": list(noise_levels),
            "num_samples": list(num_samples),
            "options": dict(options or {}),
        },
        "log": {},
        "case": {"name": "test"},
    })


class TestDatasetContract:
    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            Dataset(noise_levels=[1], num_samples=[1])

    def test_get_data_delegates_with_resolved_sample_count(self, toy):
        (x, xt), y = toy.get_data(2)
        assert len(toy.calls) == 1
        assert toy.calls[0] == (2, 4, False)
        assert x.shape == (4, 2)
        assert y.shape == (4, 4)
        assert xt.shape == (4, 1)

    def test_get_data_is_cached(self, toy):
        toy.get_data(1)
        toy.get_data(1)
        toy.get_data(1, test=True)
        assert toy.calls == [(1, 5, False), (1, 5, True)]

    def test_num_samples_override_bypasses_cache_entry(self, toy):
        toy.get_data(1, num_samples=9)
        assert toy.calls == [(1, 9, False)]

    def test_num_samples_int_is_broadcast(self):
        ds = ToyDataset(noise_levels=[1, 2, 3], num_samples=7)
        assert ds.num_samples == [7, 7, 7]

    def test_num_samples_length_mismatch_raises(self):
        with pytest.raises(DataError, match="2 entries"):
            ToyDataset(noise_levels=[1, 2, 3], num_samples=[1, 2])

    def test_empty_noise_levels_raises(self):
        with pytest.raises(DataError, match="at least one level"):
            ToyDataset(noise_levels=[], num_samples=[])

    def test_unknown_level_raises_with_available_levels(self, toy):
        with pytest.raises(DataError, match=r"Unknown level 9.*\[1, 2, 3\]"):
            toy.get_data(9)

    def test_float_levels_are_supported(self):
        ds = ToyDataset(noise_levels=[0.1, 0.5], num_samples=[2, 3])
        assert ds.get_data(0.5)[0][0].shape == (3, 2)

    def test_clear_cache_forces_reload(self, toy):
        toy.get_data(1)
        toy.clear_cache()
        toy.get_data(1)
        assert len(toy.calls) == 2

    def test_get_all_levels_returns_dicts(self, toy):
        data = toy.get_all_levels()
        assert sorted(data) == [1, 2, 3]
        assert set(data[1]) == {"x", "xt", "y"}
        assert data[2]["x"].shape == (4, 2)

    def test_get_test_data_uses_last_level(self, toy):
        (x, _xt), _y = toy.get_test_data()
        assert toy.calls[-1] == (3, 3, True)
        assert x.shape[0] == 3

    def test_num_levels_property(self, toy):
        assert toy.num_levels == 3

    @pytest.mark.parametrize("mode", [
        "not_tuple", "inputs_not_pair", "y_row_mismatch",
        "x_not_2d", "y_not_2d", "empty",
    ])
    def test_malformed_payload_raises_data_error(self, mode):
        ds = BrokenDataset(mode, noise_levels=[1], num_samples=[2])
        with pytest.raises(DataError):
            ds.get_data(1)


class TestTrainTestIndices:
    def test_split_is_disjoint_and_covers_everything(self):
        train, test = Dataset.train_test_indices(10, 4)
        assert len(train) == 4
        assert len(test) == 6
        assert set(train).isdisjoint(set(test))
        assert sorted(np.concatenate([train, test])) == list(range(10))

    def test_split_is_deterministic(self):
        first = Dataset.train_test_indices(10, 4)
        second = Dataset.train_test_indices(10, 4)
        assert np.array_equal(first[0], second[0])
        assert np.array_equal(first[1], second[1])

    def test_num_train_is_clamped(self):
        train, test = Dataset.train_test_indices(5, 50)
        assert len(train) == 4
        assert len(test) == 1

    def test_too_few_samples_raises(self):
        with pytest.raises(DataError, match="at least 2"):
            Dataset.train_test_indices(1, 1)


class TestRegistry:
    def test_register_and_create(self, clean_registry):
        @register_dataset("toy")
        class Registered(ToyDataset):
            pass

        assert "toy" in available_datasets()
        assert get_dataset_class("toy") is Registered

        config = make_config(type_name="toy")
        instance = create_dataset(config)
        assert isinstance(instance, Registered)
        assert instance.noise_levels == [1, 2]
        assert instance.num_samples == [3, 4]

    def test_options_are_forwarded(self, clean_registry):
        @register_dataset("toy")
        class Registered(ToyDataset):
            pass

        config = make_config(type_name="toy", options={"Gt": 16})
        instance = create_dataset(config)
        assert instance.options == {"Gt": 16}

    def test_create_accepts_plain_dict(self, clean_registry):
        @register_dataset("toy")
        class Registered(ToyDataset):
            pass

        instance = create_dataset({
            "dataset": {"type": "toy", "noise_levels": [1],
                        "num_samples": [2]},
        })
        assert isinstance(instance, Registered)
        assert instance.options == {}

    def test_unknown_dataset_lists_available(self, clean_registry):
        @register_dataset("known")
        class Registered(ToyDataset):
            pass

        with pytest.raises(ValueError, match="Unknown dataset 'missing'.*known"):
            get_dataset_class("missing")

    def test_unknown_dataset_with_empty_registry(self, clean_registry):
        with pytest.raises(ValueError, match="<none registered>"):
            get_dataset_class("anything")

    def test_duplicate_registration_raises(self, clean_registry):
        @register_dataset("toy")
        class First(ToyDataset):
            pass

        with pytest.raises(ValueError, match="already registered"):

            @register_dataset("toy")
            class Second(ToyDataset):
                pass

    def test_registering_non_dataset_raises(self, clean_registry):
        with pytest.raises(TypeError, match="subclass of MFCL.data.Dataset"):

            @register_dataset("bad")
            class NotADataset:
                pass

    def test_empty_name_raises(self, clean_registry):
        with pytest.raises(ValueError, match="non-empty string"):
            register_dataset("   ")
