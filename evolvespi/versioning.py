from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

class VersionManager:
    """  sandbox   git   """

    def __init__(self, repo_dir: Path):
        self.dir = Path(repo_dir).resolve()
        if not (self.dir / ".git").exists():
            self._git("init")
            self._git("config", "user.name", "outer-loop")
            self._git("config", "user.email", "outer-loop@local")

    def _git(self, *args: str) -> str:
        """  git     stdout """
        result = subprocess.run(
            ["git", "-C", str(self.dir)] + list(args),
            capture_output=True, text=True,
        )
        if result.returncode != 0 and args[0] not in ("log", "diff", "status"):
            raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr[:200]}")
        return result.stdout.strip()

    def commit(self, message: str) -> str:
        """    commit hash """
        self._git("add", "-A")
        status = self._git("status", "--porcelain")
        if not status:
            return "no_changes"
        self._git("commit", "-m", message)
        return self._git("rev-parse", "HEAD")[:8]

    def rollback(self, commit_hash: str | None = None) -> str:
        """  commit_hash=None   commit """
        if commit_hash:
            self._git("revert", "--no-edit", commit_hash)
        else:
            self._git("revert", "--no-edit", "HEAD")
        return self._git("rev-parse", "HEAD")[:8]

    def reset_to(self, commit_hash: str) -> str:
        """  commit """
        self._git("reset", "--hard", commit_hash)
        return self._git("rev-parse", "HEAD")[:8]

    def log(self, n: int = 20) -> list[dict[str, str]]:
        """  n   commit """
        output = self._git("log", f"-{n}", "--oneline", "--format=%H|%s|%ai")
        if not output:
            return []
        entries = []
        for line in output.splitlines():
            parts = line.split("|", 2)
            if len(parts) == 3:
                entries.append({
                    "hash": parts[0][:8],
                    "message": parts[1],
                    "date": parts[2],
                })
        return entries

    def diff_last(self) -> str:
        """  commit   diff """
        return self._git("diff", "HEAD~1", "HEAD")

    def status(self) -> str:
        return self._git("status", "--short")

    @property
    def head(self) -> str:
        return self._git("rev-parse", "HEAD")[:8]

def init_sandbox_repo(sandbox_dir: Path, template_dir: Path | None = None) -> VersionManager:
    """  sandbox git     """
    sandbox_dir = Path(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    if template_dir and template_dir.exists():
        import shutil
        for f in template_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, sandbox_dir / f.name)
            elif f.is_dir() and f.name != ".git":
                shutil.copytree(f, sandbox_dir / f.name, dirs_exist_ok=True)

    vm = VersionManager(sandbox_dir)
    vm.commit("init: sandbox template")
    return vm

def record_round_history(
    history_path: Path,
    round_idx: int,
    phase: str,
    agent_decision: str,
    agent_reasoning: str,
    sandbox_changes: dict[str, dict],
    metrics: dict[str, Any],
) -> None:
    """  round   shared/round_history.json """
    import json

    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text("utf-8"))
        except Exception:
            history = []

    history.append({
        "round": round_idx,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "phase": phase,
        "agent_decision": agent_decision,
        "agent_reasoning": agent_reasoning,
        "sandbox_changes": sandbox_changes,
        "metrics": metrics,
    })

    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), "utf-8")
