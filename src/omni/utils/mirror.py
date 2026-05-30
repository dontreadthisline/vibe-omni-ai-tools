import os


def setup_model_mirror(mirror_url: str = "https://hf-mirror.com", cache_dir: str = "~/.cache/omni/models"):
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = mirror_url
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = os.path.expanduser(cache_dir)
