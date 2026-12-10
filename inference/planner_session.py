"""Start the planner server for the caller, so a run is one command.

The planner runs in its own process on its own GPU. It is launched with this interpreter, waited
on until /health answers, and terminated when the run ends (including on exception).
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "servers", "planner_server.py")


class ManagedPlanner:
    """Owns a planner server for the lifetime of a run."""

    def __init__(self, *, gpu: int, port: int, model: str, optimized: bool,
                 log_path: str | None = None, timeout: float = 1800.0):
        self.url = f"http://127.0.0.1:{port}"
        self.timeout = timeout
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, SERVER, "--model", model, "--port", str(port)]
        if optimized:
            cmd.append("--optimized")
        self.log = open(log_path, "w") if log_path else subprocess.DEVNULL
        print(f"[planner] launching on GPU {gpu}, port {port}"
              + (f", log {log_path}" if log_path else ""))
        # its own process group, so terminating it does not depend on how this script was started
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        atexit.register(self.stop)

    def wait_ready(self) -> None:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"planner exited with code {self.proc.returncode}; see its log")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
                    if r.status == 200:
                        print(f"[planner] ready at {self.url}")
                        return
            except Exception:
                time.sleep(5)
        raise TimeoutError(f"planner not ready after {self.timeout:.0f}s")

    def stop(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        print("[planner] stopping")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        finally:
            if self.log is not subprocess.DEVNULL:
                self.log.close()
