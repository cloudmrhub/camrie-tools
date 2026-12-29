"""A small tqdm-like progress bar without dependencies (a leaf module: it imports nothing from camrie_tools).

On a terminal one line is redrawn in place and keeps counting the elapsed time; when the output is redirected to a
file or a pipe, a short line is printed each time another 10 % is done, so logs stay readable.
"""
import shutil
import sys
import threading
import time
from typing import Optional

_ACTIVE = []                       # open bars, innermost last; ``say`` prints around the innermost one
_STEP_PERCENT = 10                 # a redirected stream gets a line every 10 %
_REFRESH_SECONDS = 1.0


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds != seconds or seconds < 0:
        return "?"
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


class ProgressBar:
    """``Simulating slice 2/5:  40%|████████░░░░░░░░░░░░| 1.60/4 slices [00:12<00:18]``."""

    def __init__(self, total: float, desc: str = "", unit: str = "", stream=None, clock=time.monotonic) -> None:
        self.total = float(total)
        self.desc = desc
        self.unit = unit
        self.stream = stream if stream is not None else sys.stderr
        self.value = 0.0
        self._clock = clock
        self._start = clock()
        self._lock = threading.RLock()
        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._drawn = False
        self._closed = False
        self._last_step = -1
        self._stop = threading.Event()
        self._refresher: Optional[threading.Thread] = None
        self._block = "█" if self._can_encode("█░") else "#"
        self._empty = "░" if self._block == "█" else "-"
        _ACTIVE.append(self)
        self._draw()
        if self._tty:
            self._refresher = threading.Thread(target=self._refresh, daemon=True)
            self._refresher.start()

    def _can_encode(self, text: str) -> bool:
        try:
            text.encode(getattr(self.stream, "encoding", None) or "ascii")
            return True
        except (UnicodeEncodeError, LookupError):
            return False

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def fraction(self) -> float:
        return 1.0 if self.total <= 0 else min(max(self.value / self.total, 0.0), 1.0)

    def update(self, amount: float = 1) -> None:
        self.set(self.value + amount)

    def set(self, value: float, desc: Optional[str] = None) -> None:
        with self._lock:
            if self._closed:
                return
            self.value = min(max(float(value), 0.0), self.total)
            if desc is not None:
                self.desc = desc
            self._draw()

    def eta_seconds(self) -> Optional[float]:
        done = self.fraction
        if done <= 0:
            return None
        return (self._clock() - self._start) * (1 - done) / done

    def _text(self, width: Optional[int] = None) -> str:
        elapsed = format_duration(self._clock() - self._start)
        percent = f"{self.fraction * 100:3.0f}%"
        count = f"{_number(self.value)}/{_number(self.total)}" + (f" {self.unit}" if self.unit else "")
        timing = f"[{elapsed}<{format_duration(self.eta_seconds())}]"
        prefix = f"{self.desc}: " if self.desc else ""
        if width is None:
            return f"{prefix}{percent} ({count}) {timing}"
        fixed = f"{prefix}{percent}|"
        tail = f"| {count} {timing}"
        room = width - len(fixed) - len(tail)
        if room < 10:
            return f"{prefix}{percent} ({count}) {timing}"[:width]
        filled = int(room * self.fraction)
        return fixed + self._block * filled + self._empty * (room - filled) + tail

    def _draw(self) -> None:
        if self._tty:
            width = shutil.get_terminal_size((100, 20)).columns - 1
            self._write("\r" + self._text(width).ljust(width))
            self._drawn = True
            return
        step = int(self.fraction * 100) // _STEP_PERCENT
        if step > self._last_step:
            self._last_step = step
            self._write(self._text() + "\n")

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError):
            pass

    def _refresh(self) -> None:
        while not self._stop.wait(_REFRESH_SECONDS):
            with self._lock:
                if not self._closed:
                    self._draw()

    def say(self, message: str, file=None) -> None:
        """Prints a line without leaving pieces of the bar behind, then redraws the bar."""
        with self._lock:
            if self._tty and self._drawn and not self._closed:
                width = shutil.get_terminal_size((100, 20)).columns - 1
                self._write("\r" + " " * width + "\r")
            target = file if file is not None else sys.stdout
            try:
                target.write(message + "\n")
                target.flush()
            except (OSError, ValueError):
                pass
            if self._tty and not self._closed:
                self._draw()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            if self in _ACTIVE:
                _ACTIVE.remove(self)
            if self._tty:
                width = shutil.get_terminal_size((100, 20)).columns - 1
                self._write("\r" + self._text(width).ljust(width) + "\n")


def say(message: str, file=None) -> None:
    """Print ``message``; when a bar is open it is cleared and redrawn around the line."""
    if _ACTIVE:
        _ACTIVE[-1].say(message, file)
        return
    target = file if file is not None else sys.stdout
    target.write(message + "\n")
    target.flush()
