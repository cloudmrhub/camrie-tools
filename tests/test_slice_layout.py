"""Slices and lines a sequence plays, as written in its file (slice_layout), and what the pipeline does with them."""
import numpy as np
import pytest

from camrie_tools import geometry, pipeline, slice_layout
from camrie_tools.errors import SequenceError, UnsupportedAcquisitionError

GZ = 0.01                                                      # T/m
HZ_PER_MM = GZ * slice_layout.GAMMA_HZ_PER_T * 1e-3


def spin_echo_mtrk(equation, lines=8, slices=2, step_mm=5.0, fov_mm=200.0):
    """Interleaved spin echo; ``equation`` gives the line index from ctr(1) (line) for the phase-encoding table."""
    dwell = 1000.0                                             # us, one sample gradients
    unit = 1e3 / (slice_layout.GAMMA_HZ_PER_T * fov_mm * 1e-3 * dwell * 1e-6)      # mT/m for one line
    one = {"array": "one", "duration": dwell, "amplitude": 1.0}
    return {
        "settings": {}, "arrays": {"one": {"data": [1.0]}, "pulse": {"data": [1.0, 0.0]}},
        "objects": {"gz": {**one, "amplitude": GZ * 1e3}, "gy": one,
                    "ex": {"duration": 1000, "array": "pulse", "flipangle": 90, "purpose": "excitation", "freq_offset": {"type": "equation", "equation": "offset"}},
                    "re": {"duration": 1000, "array": "pulse", "flipangle": 180, "purpose": "refocusing", "freq_offset": {"type": "equation", "equation": "offset"}},
                    "adc": {"duration": 1000, "samples": 16}},
        "equations": {"offset": {"equation": f"(ctr(2)-{(slices - 1) / 2})*{step_mm * HZ_PER_MM}"},
                      "pe": {"equation": f"(({equation})-{lines // 2})*{unit}"}},
        "instructions": {
            "main": {"steps": [{"action": "loop", "counter": 1, "range": lines, "steps": [
                {"action": "loop", "counter": 2, "range": slices, "steps": [{"action": "run_block", "block": "tr"}]}]}]},
            "tr": {"steps": [
                {"action": "grad", "axis": "slice", "object": "gz", "time": 0}, {"action": "rf", "object": "ex", "time": 0},
                {"action": "grad", "axis": "phase", "object": "gy", "time": 1000,
                 "amplitude": {"type": "equation", "equation": "pe"}},
                {"action": "grad", "axis": "slice", "object": "gz", "time": 2000}, {"action": "rf", "object": "re", "time": 2000},
                {"action": "adc", "object": "adc", "time": 4000}, {"action": "mark", "time": 10000}]}}}


def layout_of(data):
    return slice_layout.MtrkPlayer(data).play().layout()


def test_slices_and_lines_come_from_the_events():
    layout = layout_of(spin_echo_mtrk("ctr(1)"))
    np.testing.assert_allclose(layout["slice_offsets_mm"], [-2.5, 2.5], atol=1e-6)
    assert layout["profiles_per_slice"] == [8, 8] and layout["slice_spacing_mm"] == pytest.approx(5.0)
    # the refocusing pulse mirrors ky
    np.testing.assert_allclose(np.array(layout["ky_per_m"][0]) * 0.2, np.arange(-3, 5), atol=1e-6)
    assert layout["problems"] == [] == slice_layout.line_problems(layout, 200.0)
    assert slice_layout.acceleration(layout, 200.0) == (1, None)


def test_int_rounds_like_the_scanner_and_the_repeated_lines_are_reported():
    wrong = layout_of(spin_echo_mtrk("(1-ctr(1)%2)*int(ctr(1)/2)+(ctr(1)%2)*(7-int(ctr(1)/2))"))
    problems = slice_layout.line_problems(wrong, 200.0)
    assert len(problems) == 2 and "repeat a phase-encoding line" in problems[0]
    right = layout_of(spin_echo_mtrk("(1-ctr(1)%2)*floor(ctr(1)/2)+(ctr(1)%2)*(7-floor(ctr(1)/2))"))
    assert slice_layout.line_problems(right, 200.0) == []


@pytest.mark.parametrize("value,expected", [(0.5, 1), (1.4, 1), (1.5, 2), (-0.5, -1), (-1.4, -1)])
def test_scanner_int(value, expected):
    assert slice_layout._scanner_int(value) == expected


@pytest.mark.parametrize("change,expected", [
    ({"mark": 10000}, []), ({"mark": 4500}, ["adc would end 500 us after its block"]),
    ({"re": 500}, ["ex and re overlap by 500 us (RF/readout)"]), ({"ex": -200}, ["ex would start 200 us before its block"])])
def test_events_which_do_not_fit_their_block_are_reported(change, expected):
    data = spin_echo_mtrk("ctr(1)")
    for step in data["instructions"]["tr"]["steps"]:
        name = step.get("object", step["action"])
        step["time"] = change.get(name, step["time"])
    player = slice_layout.MtrkPlayer(data)
    player.play()
    assert player.timing_problems == expected                  # once, not once per repetition


def test_regularly_skipped_lines_are_an_acceleration():
    layout = layout_of(spin_echo_mtrk("2*ctr(1)"))
    assert slice_layout.line_problems(layout, 200.0) == []
    assert slice_layout.acceleration(layout, 200.0) == (2, 15)


def test_an_equation_cannot_run_code():
    data = spin_echo_mtrk("ctr(1)")
    data["equations"]["pe"]["equation"] = "__import__('os').getcwd()"
    with pytest.raises(SequenceError, match="not supported"):
        layout_of(data)


def excitation(offset_mm, n=16):
    return [{"rf": {"use": "KomaMRIBase.Excitation", "freq_offset_Hz": offset_mm * HZ_PER_MM, "slice_gradient_T_per_m": GZ},
             "adc": None}, {"rf": None, "adc": {"N": n}}]


def test_profiles_are_assigned_to_the_slice_of_their_excitation():
    events = [e for z, n in ((0, 4), (-2.5, 16), (2.5, 16), (2.5, 16), (-2.5, 16)) for e in excitation(z, n)]
    assert slice_layout.profiles_by_slice(events, [-2.5, 2.5]) == [[1, 4], [2, 3]]
    kept = slice_layout.events_of_profiles(events, [1, 4])
    assert [e["rf"]["freq_offset_Hz"] for e in kept if e["rf"]] == pytest.approx([-2.5 * HZ_PER_MM] * 2)
    with pytest.raises(SequenceError, match="excites a slice at"):
        slice_layout.profiles_by_slice(events, [-20.0, 20.0])


def test_profiles_of_all_slices_are_arranged_in_the_same_line_order():
    ky = np.array([0.0, 1.0, 1.0, 0.0])                         # the second slice acquires the lines in the other order
    k = np.zeros((4 * 16, 3))
    k[:, 0], k[:, 1] = np.tile(np.arange(16.0), 4), np.repeat(ky, 16)
    events = [e for z in (-2.5, 2.5, -2.5, 2.5) for e in excitation(z)]
    data = [np.full(16, ky[p] + 10 * p, complex) for p in range(4)]
    # profiles 0, 2 belong to the first slice (lines 0, 1) and 1, 3 to the second (lines 1, 0)
    signals, used, _, _ = pipeline._collect_profiles([data, data], k, np.arange(64.0), [16] * 4, events, [-2.5, 2.5], [0, 1])
    np.testing.assert_array_equal(used[:, 0, 1], [0.0, 1.0])
    np.testing.assert_array_equal(signals[0][:, 0], [data[0][0], data[2][0]])
    np.testing.assert_array_equal(signals[1][:, 0], [data[3][0], data[1][0]])


def stack(ny=16, nx=16, fov=160.0, slices=1):
    return geometry.build_acquisition_geometry(matrix=(ny, nx), fov_mm=(fov, fov), slice_thickness_mm=3.0, slice_gap_mm=0.0,
                                               num_slices=slices, normal=[0, 0, 1], isocenter=[1.0, 2.0, 3.0])


def test_the_sequence_stack_keeps_center_and_orientation():
    out = geometry.sequence_stack_geometry(stack(), 4, 3.3)
    assert out.num_slices == 4 and out.slice_spacing_mm == 3.3
    np.testing.assert_allclose(out.slice_center(1.5), [1.0, 2.0, 3.0], atol=1e-9)
    np.testing.assert_allclose(out.axes(), stack().axes(), atol=1e-12)
    np.testing.assert_allclose(np.subtract(out.slice_center(1), out.slice_center(0)), [0, 0, 3.3], atol=1e-9)


def test_skipped_lines_are_unfolded_ideally_and_never_silently(tmp_path):
    """An object as large as the full field of view, acquired with every second line, comes back without aliasing."""
    import SimpleITK as sitk

    ny, nx, acquisition = 32, 16, stack(32, 16)
    dx, dy = (v * 1e-3 for v in acquisition.voxel_mm)
    ky = (np.arange(0, ny, 2) - ny / 2) / (ny * dy)
    k = np.zeros((ky.size, nx, 3))
    k[:, :, 0], k[:, :, 1] = (np.arange(nx) - nx / 2) / (nx * dx), ky[:, None]
    y = (np.arange(ny * 8) - (ny * 8 - 1) / 2) * dy / 8          # eight points per line
    truth = np.where(np.arange(ny * 8) < ny * 4, 1.0, 3.0)       # aliasing would mix the two halves
    bands = pipeline._bands_m(acquisition, 2)
    assert len(bands) == 4 and sum(((y >= a) & (y < b)).sum() for a, b in bands) == y.size
    signal = np.stack([[np.repeat((np.exp(-2j * np.pi * np.outer(ky, y[m])) @ truth[m])[:, None], nx, 1)
                        for a, b in bands for m in [(y >= a) & (y < b)]]])
    events = [e for _ in ky for e in excitation(0.0, nx)]
    for event in events:
        event["gradients"] = [{"area_T_s_per_m": 0.0, "peak_T_per_m": 0.0, "duration_s": 0.0, "delay": 0.0}] * 3
    arguments = (k, events, acquisition, tmp_path, "cartesian2d", "none", False)
    _, _, findings = pipeline._reconstruct_outputs(signal.sum(axis=1), *arguments, band_signal=signal)
    assert findings["parallel_imaging"]["factor"] == 2 and "ideal" in findings["parallel_imaging"]["unfolding"]
    profile = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "reconstruction.nii.gz")))[0].max(axis=1)
    low, high = profile[4:12].mean(), profile[20:28].mean()
    assert high / low == pytest.approx(3.0, rel=0.05)
    with pytest.raises(UnsupportedAcquisitionError, match="parallel imaging"):
        pipeline._reconstruct_outputs(signal.sum(axis=1), *arguments)
