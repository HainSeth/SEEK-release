"""Scoped model-loader redirection for persistent-worker qualification.

This module is intentionally narrow.  It allows legacy evaluation functions that
still call ``load_model_bundle`` internally to reuse one already-loaded
``SeekModelBundle`` while we qualify persistent GPU execution.  The original
module-level loader is restored immediately after the context exits.

Production code should prefer explicit dependency injection once the persistent
worker architecture is fully qualified.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import ModuleType
from typing import Any, Iterator

from seek.inference.loading import SeekModelBundle


def _artifact_matches(bundle: SeekModelBundle, requested: Any) -> bool:
    value = str(requested)
    if value == str(bundle.artifact.name):
        return True
    if value.isdigit():
        return str(bundle.artifact.name) == f"step_{int(value):08d}"
    return False


@contextmanager
def reuse_preloaded_bundle(
    module: ModuleType,
    bundle: SeekModelBundle,
) -> Iterator[None]:
    """Temporarily redirect ``module.load_model_bundle`` to ``bundle``.

    The adapter validates the run and artifact requested by the legacy caller so
    a persistent worker cannot silently score a different checkpoint.  It is
    process-local, scoped, and always restores the original loader.
    """

    original = getattr(module, "load_model_bundle", None)
    if original is None or not callable(original):
        raise ValueError(f"Module {module.__name__!r} does not expose load_model_bundle")

    def _reuse(*args: Any, **kwargs: Any) -> SeekModelBundle:
        if args:
            raise TypeError("Persistent bundle adapter requires keyword loader arguments")
        requested_run = kwargs.get("run")
        requested_artifact = kwargs.get("artifact")
        if str(requested_run) != str(bundle.run_name):
            raise ValueError(
                "Persistent bundle run mismatch: "
                f"requested={requested_run!r}, loaded={bundle.run_name!r}"
            )
        if not _artifact_matches(bundle, requested_artifact):
            raise ValueError(
                "Persistent bundle artifact mismatch: "
                f"requested={requested_artifact!r}, loaded={bundle.artifact.name!r}"
            )
        return bundle

    setattr(module, "load_model_bundle", _reuse)
    try:
        yield
    finally:
        setattr(module, "load_model_bundle", original)
