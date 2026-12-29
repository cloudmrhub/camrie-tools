"""Synthetic Sequence_Files for the interpretation tests: an MTRK that encodes exactly the chosen geometry quantities."""
from __future__ import annotations

import json
import os


def write_mtrk(path, *, matrix=False, fov=False, thickness=False, oversampling=None, times=None):
    """Write an MTRK whose ``infos``/``objects`` encode only the quantities set to True (matrix = 128 x 128 lines/samples).

    ``times`` is an optional mapping of explicit-unit keys (``tr_ms``, ``te_us``, ...) written into ``infos``.
    """
    infos = {"description": "synthetic fixture"}
    objects = {"rf_excitation": {"type": "rf", "duration": 2560, "flipangle": 90, "purpose": "excitation"}}
    settings = {}
    if fov:
        infos["fov"] = 300
    if matrix:
        infos["pelines"] = 128
        objects["adc_readout"] = {"type": "adc", "duration": 3840, "samples": 128, "dwelltime": 30000}
    if thickness:
        objects["rf_excitation"]["thickness"] = 5
    if oversampling is not None:
        settings["readout_os"] = oversampling
    infos.update(times or {})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"infos": infos, "settings": settings, "objects": objects}, handle)
    return str(path)


QUANTITY_NAMES = ("matrix", "fov_mm", "slice_thickness_mm")


def variant_name(encoded):
    """File name of the fixture that encodes exactly the quantities in ``encoded`` (a set of QUANTITY_NAMES)."""
    return "enc_" + ("_".join(sorted(encoded)) or "none") + ".mtrk"


def write_all_variants(directory):
    """One MTRK per subset of {matrix, fov_mm, slice_thickness_mm}; returns {frozenset(subset): path}."""
    out = {}
    for mask in range(8):
        encoded = frozenset(name for bit, name in enumerate(QUANTITY_NAMES) if mask >> bit & 1)
        out[encoded] = write_mtrk(os.path.join(directory, variant_name(encoded)), matrix="matrix" in encoded,
                                  fov="fov_mm" in encoded, thickness="slice_thickness_mm" in encoded)
    return out
