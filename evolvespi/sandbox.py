from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

class SandboxTimeout(Exception):
    pass

class SandboxCrash(Exception):
    def __init__(self, sandbox_name: str, exit_code: int, stderr: str):
        self.sandbox_name = sandbox_name
        self.exit_code = exit_code
        self.stderr = stderr
        super().__init__(f"{sandbox_name} crashed (exit={exit_code}): {stderr[:200]}")

class SandboxManager:
    """  sandbox   """

    def __init__(
        self,
        name: str,
        sandbox_dir: Path,
        timeout: int | float | None = None,  # None/<=0 =     4h
        env: dict[str, str] | None = None,
    ):
        self.name = name
        self.dir = Path(sandbox_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        if timeout is None or (isinstance(timeout, (int, float)) and timeout <= 0):
            self.timeout = None
        else:
            self.timeout = float(timeout)
        self.env = env or {}
        self.process: subprocess.Popen | None = None
        self.state_path = self.dir / "state.json"
        self.output_dir = self.dir / "output"
        self.output_dir.mkdir(exist_ok=True)

    def _write_state(self, **kw) -> None:
        """  state.json """
        state = {
            "sandbox": self.name,
            "heartbeat": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "pid": self.process.pid if self.process else None,
            **kw,
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), "utf-8")
        os.rename(tmp, self.state_path)

    def read_state(self) -> dict:
        if not self.state_path.exists():
            return {"sandbox": self.name, "status": "not_started"}
        return json.loads(self.state_path.read_text("utf-8"))

    def is_running(self) -> bool:
        if self.process is None:
            return False
        return self.process.poll() is None

    def is_alive(self) -> bool:
        """    + heartbeat   180s """
        if not self.is_running():
            return False
        try:
            state = self.read_state()
            hb = state.get("heartbeat", "")
            if hb:
                hb_ts = time.mktime(time.strptime(hb, "%Y-%m-%dT%H:%M:%S"))
                if time.time() - hb_ts > 180:
                    return False
        except Exception:
            pass
        return True

    def run(
        self,
        args: list[str],
        *,
        extra_env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> dict:
        """  sandbox

        args: runner.py     ["--config", "config.json"]
         : {"status": "done"|"timeout"|"crashed", "output": {...}, "error": "..."}
        """
        cwd = Path(cwd) if cwd else self.dir

        full_env = {**os.environ, **self.env}
        if extra_env:
            full_env.update(extra_env)

        runner = self.dir / "runner.py"
        if not runner.exists():
            raise FileNotFoundError(f"sandbox   runner.py: {runner}")

        cmd = [shlex.quote(str(runner))] + [str(a) for a in args]
        python = full_env.get("SANDBOX_PYTHON",
                              os.environ.get("SANDBOX_PYTHON", "python3"))
        venv_bin = str(Path(python).parent)
        full_env["PATH"] = f"{venv_bin}:{full_env.get('PATH', '')}"
        full_cmd = [python, str(runner)] + [str(a) for a in args]
        print(f"[sandbox] python={python} runner={runner}", flush=True)

        self._write_state(status="starting")

        stdout_file = (self.dir / "stdout.log").open("w")
        stderr_file = (self.dir / "stderr.log").open("w")
        self.process = subprocess.Popen(
            full_cmd,
            cwd=str(cwd),
            env=full_env,
            stdout=stdout_file,
            stderr=stderr_file,
            text=True,
        )

        self._write_state(status="running", pid=self.process.pid)

        try:
            if self.timeout is None:
                exit_code = self.process.wait()
            else:
                exit_code = self.process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self._kill()
            return {
                "status": "timeout",
                "output": self._read_output(),
                "error": f"  ({self.timeout}s)",
            }

        if exit_code != 0:
            stderr_path = self.dir / "stderr.log"
            err_msg = ""
            if stderr_path.exists():
                err_msg = stderr_path.read_text("utf-8")[-500:]
            self._write_state(status="crashed", exit_code=exit_code,
                              error=err_msg)
            return {
                "status": "crashed",
                "exit_code": exit_code,
                "output": self._read_output(),
                "error": err_msg,
            }

        self._write_state(status="done", exit_code=0)
        return {
            "status": "done",
            "output": self._read_output(),
            "error": None,
        }

    def run_async(self, args: list[str], **kw) -> None:
                cwd = kw.get("cwd", self.dir)
        full_env = {**os.environ, **self.env}
        if kw.get("extra_env"):
            full_env.update(kw["extra_env"])
        python = full_env.get("SANDBOX_PYTHON", "python3")
        full_cmd = [python, str(self.dir / "runner.py")] + [str(a) for a in args]

        self.process = subprocess.Popen(
            full_cmd, cwd=str(cwd), env=full_env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self._write_state(status="running", pid=self.process.pid)

    def monitor_heartbeat(self, check_interval: int = 60) -> str:
        """  check_interval   heartbeat   """
        while self.is_running():
            time.sleep(check_interval)
            if not self.is_alive():
                self._kill()
                return "timeout_or_stuck"
        if self.process and self.process.returncode != 0:
            return "crashed"
        return "done"

    def _kill(self) -> None:
                if self.process is None:
            return
        try:
            self.process.send_signal(signal.SIGTERM)
            time.sleep(30)
            if self.process.poll() is None:
                self.process.kill()
                time.sleep(10)
        except Exception:
            pass
        self._write_state(status="killed")

    def _read_output(self) -> dict:
        """  sandbox   output/*.json """
        result = {}
        for f in sorted(self.output_dir.glob("*.json")):
            try:
                result[f.stem] = json.loads(f.read_text("utf-8"))
            except Exception:
                result[f.stem] = {"_error": f"parse failed: {f}"}
        return result

    def cleanup(self) -> None:
        """  sandbox kill   """
        if self.process and self.process.poll() is None:
            self._kill()
