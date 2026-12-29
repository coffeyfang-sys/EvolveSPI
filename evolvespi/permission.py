from __future__ import annotations

import re
from pathlib import Path

FORBIDDEN_TARGETS = {
    "orchestrator.py",
    "sandbox_mgr.py",
    "version_mgr.py",
    "permission_guard.py",
    "agent_schema.json",
    "runner.py",  #
}

DANGEROUS_PATTERNS = [
    r'\beval\s*\(',
    r'\bexec\s*\(',
    r'\bexecfile\s*\(',
    r'\bcompile\s*\(',
    r'\b__import__\s*\(',
    r'\bsubprocess\b',
    r'\bos\.system\b',
    r'\bos\.popen\b',
    r'\bimportlib\.import_module\b',
    r'\bopen\s*\([^)]*[\"\'][wa][\"\']',  # open with write/append mode
]

API_KEY_PATTERNS = [
    r'sk-[a-zA-Z0-9_-]{20,}',
    r'AIza[0-9A-Za-z_-]{35}',
    r'sk-ant-api[0-9]{2}-[a-zA-Z0-9_-]+',
    r'hf_[a-zA-Z0-9]+',
]

class PermissionError(Exception):
        pass

class PermissionGuard:
    
    def __init__(self, sandbox_root: Path):
        self.root = Path(sandbox_root).resolve()

    def _resolve(self, target: str) -> Path:
        """  target   sandbox_root   """
        p = (self.root / target).resolve()
        if not str(p).startswith(str(self.root)):
            raise PermissionError(f"target  : {target} (resolved={p})")
        return p

    def _check_forbidden(self, path: Path) -> None:
        if path.name in FORBIDDEN_TARGETS:
            raise PermissionError(f" : {path.name}")

    def _check_dangerous(self, content: str) -> None:
        for pat in DANGEROUS_PATTERNS:
            if re.search(pat, content):
                raise PermissionError(f"code  : {pat}")

    def _check_api_key(self, content: str) -> None:
        for pat in API_KEY_PATTERNS:
            m = re.search(pat, content)
            if m:
                raise PermissionError(f"code   API key: {m.group()[:30]}...")

    def _check_patch_size(self, patch: str, max_lines: int = 200) -> int:
        """  patch   +/-   """
        changed = sum(1 for line in patch.splitlines()
                      if line.startswith('+') and not line.startswith('+++'))
        if changed > max_lines:
            raise PermissionError(
                f"  {changed} > {max_lines}  ")
        return changed

    def check_read(self, target: str) -> Path:
        """  target   sandbox_root   """
        p = self._resolve(target)
        if not p.exists():
            raise PermissionError(f" : {target}")
        return p

    def check_write(self, target: str, new_content: str) -> Path:
        """  config.json   """
        p = self._resolve(target)
        self._check_forbidden(p)
        self._check_dangerous(new_content)
        self._check_api_key(new_content)
        if not p.suffix == '.json' and target != 'evo_goal.txt':
            raise PermissionError(f"WRITE   .json   evo_goal.txt: {target}")
        return p

    def check_modify(self, target: str, patch: str) -> Path:
        """  MODIFY     .py   """
        p = self._resolve(target)
        self._check_forbidden(p)
        if p.suffix != '.py':
            raise PermissionError(f"MODIFY   .py  : {target}")
        if not p.exists():
            raise PermissionError(f"MODIFY  : {target}")
        self._check_dangerous(patch)
        self._check_api_key(patch)
        self._check_patch_size(patch)
        return p

    def check_add(self, target: str, content: str) -> Path:
        """  ADD     """
        p = self._resolve(target)
        self._check_forbidden(p)
        if p.exists():
            raise PermissionError(f"ADD    : {target}")
        self._check_dangerous(content)
        self._check_api_key(content)
        if len(content.splitlines()) > 500:
            raise PermissionError(
                f"  {len(content.splitlines())} > 500")
        return p

def validate_agent_action(
    action: str,
    target: str,
    content_or_patch: str,
    sandbox_root: Path,
) -> Path:
    """  Agent     target

    Raises PermissionError on rejection.
    """
    guard = PermissionGuard(sandbox_root)
    action = action.upper().strip()

    if action == "READ":
        return guard.check_read(target)
    elif action == "WRITE":
        return guard.check_write(target, content_or_patch)
    elif action == "MODIFY":
        return guard.check_modify(target, content_or_patch)
    elif action == "ADD":
        return guard.check_add(target, content_or_patch)
    else:
        raise PermissionError(f"  action: {action}   READ/WRITE/MODIFY/ADD")
