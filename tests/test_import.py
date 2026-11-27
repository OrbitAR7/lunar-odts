import importlib


def test_package_imports_with_version():
    import lunar_odts

    assert lunar_odts.__version__ == "0.1.0"


def test_lunarnav_importable():
    assert importlib.import_module("lunarnav") is not None
