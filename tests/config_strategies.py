"""Shared hypothesis strategies and fixtures for the configuration, CLI and rejection property tests."""
from __future__ import annotations

from hypothesis import strategies as st

from camrie_tools import configuration as cfg


def quantized(low: float, high: float) -> st.SearchStrategy:
    """Floats that are multiples of 1/1024: exact in binary and printed without an exponent (CLI round trip)."""
    return st.integers(int(low * 1024), int(high * 1024)).map(lambda i: i / 1024)


positive = quantized(0.125, 500.0)
vector3 = st.lists(quantized(-500.0, 500.0), min_size=3, max_size=3)


@st.composite
def method_parameters(draw, methods):
    """Valid values for a random subset of the parameters used by ``methods``."""
    used = {p for m in methods for p in cfg.METHOD_PARAMETERS[m]}
    out = {}
    if "spacing_mm" in used and draw(st.booleans()):
        out["spacing_mm"] = draw(st.lists(quantized(0.5, 20.0), min_size=3, max_size=3))
    elif "subdivisions" in used and draw(st.booleans()):
        out["subdivisions"] = draw(st.lists(st.integers(1, 64), min_size=3, max_size=3))
    if "jitter" in used and draw(st.booleans()):
        out["jitter"] = draw(quantized(0.0, 1.0))
    for key in ("samples_per_voxel", "boundary_samples"):
        if key in used and draw(st.booleans()):
            out[key] = draw(st.integers(2, 4096))
    if "min_distance_mm" in used and draw(st.booleans()):
        out["min_distance_mm"] = draw(quantized(0.125, 50.0))
    if "base_samples" in used and draw(st.booleans()):
        out["base_samples"] = draw(st.integers(1, 8))
        out["refined_samples"] = draw(st.integers(out["base_samples"], 64))
    if "refine_threshold" in used and draw(st.booleans()):
        out["refine_threshold"] = draw(quantized(0.0, 1.0))
    if "max_cell_mm" in used and draw(st.booleans()):
        out["max_cell_mm"] = draw(quantized(1.0, 64.0))
        out["min_cell_mm"] = draw(quantized(0.125, out["max_cell_mm"]))
    return out


@st.composite
def method_group(draw):
    """reference + methods + parameters, which are only valid together."""
    reference = draw(st.sampled_from(cfg.REFERENCES))
    methods = draw(st.lists(st.sampled_from(cfg.SAMPLING_METHODS), min_size=1, max_size=4, unique=True))
    if reference == "body":
        methods = [m for m in methods if m not in cfg.BODY_REFERENCE_UNSUPPORTED] or ["regular"]
    return dict(isochromat_reference=reference, isochromat_method=methods,
                method_parameters=draw(method_parameters(methods)))


@st.composite
def prescription_group(draw):
    geometry = draw(st.sampled_from(["default", "normal", "normal_isocenter"]))
    out = {}
    if geometry != "default":
        out["slice_normal"] = draw(vector3.filter(lambda v: sum(x * x for x in v) > 1e-2))
    if geometry == "normal_isocenter":
        out["isocenter_mm"] = draw(vector3)
    return out


@st.composite
def valid_kwargs(draw, files, explicit_seed=False):
    """Pipeline_API keyword arguments that resolve successfully."""
    kw = dict(
        rho_path=files["rho"], t1_path=files["t1"], t2_path=files["t2"], sequence_file=files["seq"],
        output_dir=files["out"], b0=draw(quantized(0.125, 12.0)),
        num_slices=draw(st.integers(1, 20)), slice_gap_mm=draw(quantized(0.0, 10.0)),
        margin_mm=draw(st.lists(quantized(0.0, 20.0), min_size=3, max_size=3)),
        seed=draw(st.integers(0, 2 ** 32 - 1) if explicit_seed else st.one_of(st.none(), st.integers(0, 2 ** 32 - 1))),
        use_gpu=draw(st.booleans()), n_threads=draw(st.integers(1, 64)), parallel_slices=draw(st.integers(1, 16)),
        cpu_percent=draw(quantized(1.0, 100.0)),
        apply_hamming=draw(st.booleans()), save_complex=draw(st.booleans()), save_raw=draw(st.booleans()),
        image_oversampling=draw(st.sampled_from(cfg.OVERSAMPLING_CHOICES)),
        kspace_oversampling=draw(st.sampled_from(cfg.OVERSAMPLING_CHOICES)),
        save_isochromats=draw(st.booleans()), debug=draw(st.booleans()),
    )
    kw.update(draw(method_group()))
    kw.update(draw(prescription_group()))
    if draw(st.booleans()):
        kw["delta_w_path"] = files["dw"]
    if draw(st.booleans()):
        kw["units"] = {"rho": draw(st.sampled_from(["percent", "fraction"])),
                       "t2": draw(st.sampled_from(["ms", "s"]))}
    return kw
