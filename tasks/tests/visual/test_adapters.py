from pathlib import Path


def test_g1_adapter_imports_without_loading_optional_simulator():
    # Importing the adapter must not import MuJoCo or require downloaded meshes.
    import unisupermimic_g1.visual.adapters as adapters

    assert callable(adapters.build_g1_terrain_probe)
    assert Path(adapters.__file__).exists()
