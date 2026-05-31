import enum
import subprocess
import signal
import os
import sys
from typing import Optional, Dict
import httpx


class ServiceStatus(enum.Enum):
    RUNNING = "running"
    STOPPED = "stopped"
    UNKNOWN = "unknown"


SERVICE_CONFIG = {
    "ollama": {
        "health_url": "http://localhost:11434/v1/models",
        "health_method": "GET",
        "port": 11434,
        "start_cmd": None,
        "systemd_unit": "ollama.service",
    },
    "vllm": {
        "health_url": "http://localhost:8000/health",
        "health_method": "GET",
        "port": 8000,
        "start_cmd": [sys.executable, "-m", "vllm.entrypoints.openai.api_server"],
        "systemd_unit": None,
    },
    "sglang": {
        "health_url": "http://localhost:30000/health",
        "health_method": "GET",
        "port": 30000,
        "start_cmd": [sys.executable, "-m", "sglang.launch_server"],
        "systemd_unit": None,
    },
    "comfyui": {
        "health_url": "http://localhost:8188/",
        "health_method": "GET",
        "port": 8188,
        "start_cmd": ["comfyui"],
        "systemd_unit": None,
    },
}


class ServiceManager:
    def __init__(self):
        self._processes: Dict[str, subprocess.Popen] = {}

    def check(self, service_name: str) -> ServiceStatus:
        cfg = SERVICE_CONFIG.get(service_name)
        if not cfg:
            return ServiceStatus.UNKNOWN

        url = cfg["health_url"]
        method = cfg["health_method"]
        try:
            client = httpx.Client(timeout=3)
            if method == "GET":
                resp = client.get(url)
            else:
                resp = client.post(url)
            return ServiceStatus.RUNNING if resp.status_code < 500 else ServiceStatus.STOPPED
        except httpx.ConnectError:
            return ServiceStatus.STOPPED
        except Exception:
            return ServiceStatus.UNKNOWN

    def start(self, service_name: str, model: Optional[str] = None, host: str = "0.0.0.0") -> bool:
        cfg = SERVICE_CONFIG.get(service_name)
        if not cfg or not cfg["start_cmd"]:
            return False

        if self.check(service_name) == ServiceStatus.RUNNING:
            return True

        cmd = list(cfg["start_cmd"])
        cmd.extend(["--host", host, "--port", str(cfg["port"])])
        if model and service_name in ("vllm", "sglang"):
            cmd.extend(["--model", model])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setpgrp,
        )
        self._processes[service_name] = proc
        return True

    def stop(self, service_name: str) -> bool:
        if service_name in self._processes:
            proc = self._processes[service_name]
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            del self._processes[service_name]
            return True
        return False

    def status_all(self) -> Dict[str, ServiceStatus]:
        return {name: self.check(name) for name in SERVICE_CONFIG}
