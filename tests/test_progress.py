import io

from camrie_tools import progress, simulation


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_format_duration():
    assert progress.format_duration(75) == "01:15"
    assert progress.format_duration(3725) == "1:02:05"
    assert progress.format_duration(None) == "?"


def test_redirected_output_prints_a_line_per_ten_percent_step():
    stream, clock = io.StringIO(), Clock()
    with progress.ProgressBar(4, "Preparing slices", "slice", stream=stream, clock=clock) as bar:
        clock.now = 10
        bar.update()
        bar.update()
        clock.now = 20
        bar.update()
        bar.update()
    lines = stream.getvalue().splitlines()
    assert "\r" not in stream.getvalue()
    assert [line.split("%")[0].split()[-1] for line in lines] == ["0", "25", "50", "75", "100"]
    assert lines[-1] == "Preparing slices: 100% (4/4 slice) [00:20<00:00]"


def test_small_steps_do_not_flood_a_redirected_stream():
    stream = io.StringIO()
    with progress.ProgressBar(1000, "x", stream=stream) as bar:
        for _ in range(1000):
            bar.update()
    assert len(stream.getvalue().splitlines()) <= 12


def test_terminal_redraws_one_line_and_say_keeps_it_clean(monkeypatch):
    monkeypatch.setattr(progress.shutil, "get_terminal_size", lambda fallback=None: type("S", (), {"columns": 60})())
    stream, out = FakeTerminal(), io.StringIO()
    bar = progress.ProgressBar(2, "Simulating", "slice", stream=stream)
    bar.set(1)
    bar.say("slice 0: done", file=out)
    bar.close()
    assert out.getvalue() == "slice 0: done\n"
    drawn = stream.getvalue()
    assert drawn.count("\n") == 1 and drawn.endswith("\n")   # only the final redraw ends the line
    assert " 50%|" in drawn and "1/2 slice" in drawn
    assert all(len(part) <= 59 for part in drawn.replace("\n", "\r").split("\r") if part)


def test_value_is_clamped_and_total_zero_is_complete():
    with progress.ProgressBar(2, stream=io.StringIO()) as bar:
        bar.set(5)
        assert bar.fraction == 1.0
    with progress.ProgressBar(0, stream=io.StringIO()) as empty:
        assert empty.fraction == 1.0


def test_say_without_a_bar_prints(capsys):
    progress.say("hello")
    assert capsys.readouterr().out == "hello\n"


KOMA_OUTPUT = [
    "CAMRIE v2 batch: sequence x.seq  B0 3.0 T  backend cpu\n",
    "  entry 1/2: slice_0.h5\n",
    "\n",
    "Running simulation...   2%|█                             |  ETA: 0:16:45\n",
    "   simulated_blocks: 2\n",
    "          rf_blocks: 1\n",
    "        acq_samples: 0\n",
    "\x1b[1A\x1b[K\n",
    "Running simulation...  50%|███████████████               |  ETA: 0:00:23\n",
    "    84888 isochromats, 64 profiles\n",
    "  entry 2/2: slice_1.h5\n",
    "Running simulation... 100%|██████████████████████████████| Time: 0:00:09\n",
    "batch complete: 2 entries, 1 sequence load(s)\n",
]


def test_koma_progress_lines_become_one_bar_and_other_lines_pass_through(monkeypatch):
    monkeypatch.setattr(progress, "sys", type("S", (), {"stderr": io.StringIO(), "stdout": io.StringIO()})())
    view = simulation._SimulationProgress()
    kept, seen = [], []
    for line in KOMA_OUTPUT:
        if not view.consumed(line):
            kept.append(line.strip())
        if view.bar is not None:
            seen.append(view.bar.value)
    assert kept == [KOMA_OUTPUT[0].strip(), "entry 1/2: slice_0.h5", "84888 isochromats, 64 profiles",
                    "entry 2/2: slice_1.h5", "batch complete: 2 entries, 1 sequence load(s)"]
    assert 0.02 in seen and 0.5 in seen and 1.0 in seen
    assert view.bar.value == 2.0
    view.close(completed=True)


def test_unrecognised_output_is_never_swallowed():
    view = simulation._SimulationProgress()
    assert not view.consumed("[ Info: Loading sequence x.seq ...\n")
    assert not view.consumed("Running simulation...  50%|\n")     # no bar yet: shown as it is
    assert view.bar is None
