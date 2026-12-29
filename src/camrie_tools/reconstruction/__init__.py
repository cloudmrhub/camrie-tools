"""Reconstructor registry."""

from __future__ import annotations

from camrie_tools.errors import ConfigurationError, UnsupportedAcquisitionError  # noqa: F401


def get_reconstructor(name):
    """Return the reconstruction module registered under ``name``."""
    from camrie_tools.reconstruction import cartesian2d

    registry = {"cartesian2d": cartesian2d}
    if name not in registry:
        raise ConfigurationError(
            f"Unknown reconstruction {name!r}; available: {', '.join(sorted(registry))}")
    return registry[name]
