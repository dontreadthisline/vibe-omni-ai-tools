from omni.errors import (
    OmniError,
    ServiceUnavailableError,
    ModelNotFoundError,
    ConfigError,
    APIError,
)


def test_service_unavailable_error_has_exit_code_2():
    err = ServiceUnavailableError("Ollama is not running")
    assert err.exit_code == 2


def test_model_not_found_error_has_exit_code_3():
    err = ModelNotFoundError("llava model not pulled")
    assert err.exit_code == 3


def test_config_error_has_exit_code_4():
    err = ConfigError("missing api_key")
    assert err.exit_code == 4


def test_api_error_has_exit_code_5():
    err = APIError("rate limit exceeded")
    assert err.exit_code == 5


def test_omni_error_default_exit_code_is_1():
    err = OmniError("something went wrong")
    assert err.exit_code == 1
