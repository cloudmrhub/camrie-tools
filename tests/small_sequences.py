"""A disc phantom and three small Pulseq sequences (spoiled GRE, spin echo, two-slice turbo spin echo) that a laptop simulates in seconds."""
import numpy as np

N, FOV, THICKNESS = 32, 0.128, 5e-3


def write_body_model(folder):
    import SimpleITK as sitk

    x, z = (np.arange(64) - 31.5) * 2.0, (np.arange(12) - 5.5) * 2.0
    _, yy, xx = np.meshgrid(z, x, x, indexing="ij")
    body = xx ** 2 + (yy / 0.8) ** 2 < 50 ** 2
    spot = (xx - 15) ** 2 + (yy - 10) ** 2 < 14 ** 2
    paths = {}
    for name, values in {"rho": body * 100.0 - spot * 30, "t1": np.where(spot, 1400.0, 700.0),
                         "t2": np.where(spot, 110.0, 70.0), "delta_w": spot * 200.0}.items():
        image = sitk.GetImageFromArray(values.astype(np.float32))
        image.SetSpacing((2.0, 2.0, 2.0))
        image.SetOrigin((x[0], x[0], z[0]))
        paths[f"{name}_path"] = str(folder / f"{name}.nii.gz")
        sitk.WriteImage(image, paths[f"{name}_path"])
    return paths


def write_sequence(path, kind):
    import pypulseq as pp

    system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", rf_ringdown_time=2e-5,
                     rf_dead_time=1e-4, adc_dead_time=1e-5)

    def pulse(degrees, use, phase=0.0):
        return pp.make_sinc_pulse(flip_angle=np.radians(degrees), duration=2e-3, slice_thickness=THICKNESS, apodization=0.5,
                                  time_bw_product=4, delay=1e-4, system=system, return_gz=True, use=use, phase_offset=phase)[:2]

    def trapezoid(axis, area, duration):
        return pp.make_trapezoid(axis, area=area, duration=duration, system=system)

    def pause(duration):
        return pp.make_delay(round(duration / 1e-5) * 1e-5)

    seq = pp.Sequence(system)
    gx = pp.make_trapezoid("x", flat_area=N / FOV, flat_time=3.2e-3, system=system)
    adc = pp.make_adc(N, duration=3.2e-3, delay=gx.rise_time, system=system)
    if kind == "gre":
        rf, gz = pulse(30, "excitation")
        phase = step = 0.0
        for i in range(-20, N):                              # 20 dummy pulses, RF and gradient spoiling
            rf.phase_offset = adc.phase_offset = np.radians(phase)
            step = (step + 117) % 360
            phase = (phase + step) % 360
            area = (max(i, 0) - N // 2) / FOV
            seq.add_block(rf, gz)
            seq.add_block(trapezoid("x", -gx.area / 2, 1e-3), trapezoid("y", area, 1e-3), trapezoid("z", -gz.area / 2, 1e-3))
            seq.add_block(*((gx, adc) if i >= 0 else (gx,)))
            seq.add_block(trapezoid("y", -area, 2e-3), trapezoid("z", 4 / THICKNESS, 2e-3))
            seq.add_block(pause(2e-3))
    elif kind == "tse":
        rf, gz = pulse(90, "excitation")
        rf2, gz2 = pulse(180, "refocusing", np.pi / 2)
        half, echoes = 6e-3, 4                               # half the echo spacing
        after = half - (pp.calc_duration(gz2) - rf2.delay - 1e-3) - 1e-3 - pp.calc_duration(gx) / 2
        before = half - (pp.calc_duration(gz) - rf.delay - 1e-3) - 2e-3 - rf2.delay - 1e-3
        crusher = trapezoid("z", 3 / THICKNESS, 1e-3)
        for shot in range(N // echoes):
            for position in (-6e-3, 6e-3):
                for event, gradient, phase in ((rf, gz, 0.0), (rf2, gz2, np.pi / 2)):
                    event.freq_offset = gradient.amplitude * position
                    event.phase_offset = phase - 2 * np.pi * event.freq_offset * 1e-3     # the phase at the pulse center
                seq.add_block(rf, gz)
                seq.add_block(trapezoid("x", gx.area / 2, 1e-3), trapezoid("z", -gz.area / 2, 1e-3))
                seq.add_block(pause(before))
                seq.add_block(crusher)
                for echo in range(echoes):
                    area = (echo * (N // echoes) + shot - N // 2) / FOV
                    seq.add_block(rf2, gz2)
                    seq.add_block(crusher, trapezoid("y", area, 1e-3))
                    seq.add_block(pause(after))
                    seq.add_block(gx, adc)
                    seq.add_block(pause(after))
                    seq.add_block(crusher, trapezoid("y", -area, 1e-3))
                seq.add_block(trapezoid("z", 6 / THICKNESS, 3e-3))
                seq.add_block(pause(0.25))
    else:
        rf, gz = pulse(90, "excitation")
        rf2, gz2 = pulse(180, "refocusing", np.pi / 2)
        half = 10e-3                                         # half the echo time
        before = half - (pp.calc_duration(gz) - rf.delay - 1e-3) - 3e-3 - rf2.delay - 1e-3
        after = half - (pp.calc_duration(gz2) - rf2.delay - 1e-3) - 1.5e-3 - pp.calc_duration(gx) / 2
        crusher = trapezoid("z", 3 / THICKNESS, 1.5e-3)
        for i in range(N):
            seq.add_block(rf, gz)
            seq.add_block(trapezoid("x", gx.area / 2, 1.5e-3), trapezoid("z", -gz.area / 2, 1.5e-3))
            seq.add_block(pause(before))
            seq.add_block(crusher)
            seq.add_block(rf2, gz2)
            seq.add_block(crusher, trapezoid("y", (i - N // 2) / FOV, 1.5e-3))
            seq.add_block(pause(after))
            seq.add_block(gx, adc)
            seq.add_block(trapezoid("z", 6 / THICKNESS, 3e-3))
            seq.add_block(pause(0.27))
    seq.set_definition("FOV", [FOV, FOV, THICKNESS])
    seq.set_definition("Name", kind)
    seq.write(str(path))
    return str(path)
