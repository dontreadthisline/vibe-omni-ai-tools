class OmniError(Exception):
    exit_code: int = 1

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ServiceUnavailableError(OmniError):
    exit_code = 2


class ModelNotFoundError(OmniError):
    exit_code = 3


class ConfigError(OmniError):
    exit_code = 4


class APIError(OmniError):
    exit_code = 5
