"""Resolve a vLLM-capable Python interpreter for SEEK inference runners."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


AI_RESEARCH_ENV_VLLM_VENV_DIR = "AI_RESEARCH_ENV_VLLM_VENV_DIR"


def _absolute_without_resolving(path: Path) -> Path:
    """Return an absolute path while preserving virtual-environment symlinks.

    Python virtual environments commonly expose ``bin/python`` as a symlink to
    a base interpreter. Resolving that symlink changes Python's environment
    discovery and can bypass the venv's site-packages, so interpreter launch
    paths must remain lexical rather than canonicalized through ``realpath``.
    """

    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _same_interpreter(left: Path, right: Path) -> bool:
    # Deliberately do not resolve symlinks here. Two venv launchers can point to
    # the same base Python binary while providing different site-packages.
    return _absolute_without_resolving(left) == _absolute_without_resolving(right)


def interpreter_has_vllm(python: Path) -> bool:
    """Return whether ``python`` can discover the vLLM package without importing it."""

    python = _absolute_without_resolving(Path(python))
    if not python.exists():
        return False
    probe = (
        "import importlib.util,sys; "
        "sys.exit(0 if importlib.util.find_spec('vllm') is not None else 1)"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", probe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def ai_research_env_vllm_python() -> Path:
    """Return the canonical ai-research-env companion vLLM interpreter path."""

    configured = os.environ.get(AI_RESEARCH_ENV_VLLM_VENV_DIR)
    venv_dir = (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".venvs/ai-research-env-vllm"
    )
    return _absolute_without_resolving(venv_dir / "bin/python")


def resolve_vllm_python(
    *,
    project_root: Path,
    explicit: Path | None = None,
    current_python: Path | None = None,
) -> Path:
    """Resolve the vLLM interpreter used by SEEK inference.

    Resolution order is explicit override, the canonical ai-research-env
    companion runtime, an active interpreter that already provides vLLM, then
    SEEK's legacy project-local vLLM environment.
    """

    project_root = Path(project_root).resolve()
    active = _absolute_without_resolving(
        Path(sys.executable if current_python is None else current_python)
    )

    if explicit is not None:
        requested = Path(explicit).expanduser()
        selected = (
            _absolute_without_resolving(requested)
            if requested.is_absolute()
            else _absolute_without_resolving(project_root / requested)
        )
        if not selected.exists():
            raise FileNotFoundError(f"Explicit vLLM interpreter not found: {selected}")
        if not interpreter_has_vllm(selected):
            raise RuntimeError(f"Explicit interpreter cannot discover vllm: {selected}")
        return selected

    companion = ai_research_env_vllm_python()
    legacy_fallback = _absolute_without_resolving(project_root / ".venv-vllm/bin/python")
    candidates: list[Path] = []
    for candidate in (companion, active, legacy_fallback):
        if any(_same_interpreter(candidate, existing) for existing in candidates):
            continue
        candidates.append(candidate)

    for candidate in candidates:
        if interpreter_has_vllm(candidate):
            return candidate

    rendered = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "No vLLM-capable Python interpreter found. Checked: "
        f"{rendered}. Bootstrap the ai-research-env vLLM companion runtime with "
        "scripts/bootstrap-efabric-vllm.sh, pass --vllm-python explicitly, or "
        "use scripts/setup_vllm_env.sh for the legacy SEEK-local fallback."
    )
