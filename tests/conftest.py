import pytest


@pytest.fixture
def clean_env():
    import os
    old_hf_endpoint = os.environ.pop("HF_ENDPOINT", None)
    old_hf_home = os.environ.pop("HF_HOME", None)
    yield
    if old_hf_endpoint is not None:
        os.environ["HF_ENDPOINT"] = old_hf_endpoint
    if old_hf_home is not None:
        os.environ["HF_HOME"] = old_hf_home
