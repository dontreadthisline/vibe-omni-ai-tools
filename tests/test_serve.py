import httpx
from unittest.mock import patch, MagicMock
from omni.serve.manager import ServiceManager, ServiceStatus


def test_service_manager_check_ollama_running(httpx_mock):
    httpx_mock.add_response(url="http://localhost:11434/v1/models", method="GET", json={"data": []})
    manager = ServiceManager()
    status = manager.check("ollama")
    assert status == ServiceStatus.RUNNING


def test_service_manager_check_ollama_stopped(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
    manager = ServiceManager()
    status = manager.check("ollama")
    assert status == ServiceStatus.STOPPED


def test_service_manager_check_vllm_running(httpx_mock):
    httpx_mock.add_response(url="http://localhost:8000/health", method="GET", status_code=200)
    manager = ServiceManager()
    status = manager.check("vllm")
    assert status == ServiceStatus.RUNNING


def test_service_manager_status_all():
    manager = ServiceManager()
    with patch.object(manager, "check", return_value=ServiceStatus.RUNNING):
        statuses = manager.status_all()
        assert "ollama" in statuses
        assert "vllm" in statuses
        assert "sglang" in statuses
        assert "comfyui" in statuses
        assert all(s == ServiceStatus.RUNNING for s in statuses.values())


def test_service_manager_start_vllm():
    manager = ServiceManager()
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        result = manager.start("vllm", model="Qwen/Qwen3-VL-8B")
        assert result is True
        mock_popen.assert_called_once()
