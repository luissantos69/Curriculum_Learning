def test_package_imports():
    import MFCL as curriculum_learning
    assert hasattr(curriculum_learning, "get_config")
    assert hasattr(curriculum_learning, "MLP")
    assert hasattr(curriculum_learning, "DeepONet_MLP")
    assert hasattr(curriculum_learning, "get_data")
    assert hasattr(curriculum_learning, "train")
    assert hasattr(curriculum_learning, "Curriculum")


def test_all_matches_exports():
    import  MFCL as curriculum_learning
    expected = [
        "get_config", "MLP", "DeepONet_MLP",
        "get_data", "train", "Curriculum",
    ]
    assert set(curriculum_learning.__all__) == set(expected)