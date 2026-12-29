"""CAMRIE error hierarchy (a leaf module: it imports nothing from camrie_tools)."""

from __future__ import annotations


class CamrieError(Exception):
    """Base class of every error CAMRIE raises on purpose."""


class ConfigurationError(CamrieError, ValueError):
    """An input, file or combination of inputs is invalid. Raised before anything is simulated."""


class SequenceError(CamrieError, ValueError):
    """A Sequence_File cannot be read or interpreted."""


class SimulationError(CamrieError, RuntimeError):
    """The Julia/KomaMRI simulation failed or produced unusable data."""


class GpuUnavailableError(SimulationError):
    """A GPU was requested and is not available."""


class UnsupportedAcquisitionError(CamrieError, RuntimeError):
    """The selected Reconstructor cannot reconstruct the acquisition."""


class ReconstructionError(CamrieError, RuntimeError):
    """Reconstruction failed (for example a sample-count mismatch)."""


class ExportError(CamrieError, RuntimeError):
    """The exported image does not match the prescribed geometry."""
