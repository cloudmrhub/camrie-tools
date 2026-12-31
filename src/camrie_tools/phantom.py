"""Generate a deterministic, asymmetric NIfTI example body model for local testing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Sequence

import numpy as np

from camrie_tools.geometry import replace_file


def generate(
    output: Path,
    size: Sequence[int] = (32, 32, 32),
    spacing_mm: Sequence[float] = (2.0, 2.0, 2.0),
    overwrite: bool = False,
    phantom_type: str = "asymmetric",
    inner_radius_mm: float = 12.0,
    outer_radius_mm: float = 24.0,
    rho_inner_percent: float = 110.0,
    rho_outer_percent: float = 70.0,
    t1_inner_ms: float = 1200.0,
    t1_outer_ms: float = 900.0,
    t2_inner_ms: float = 110.0,
    t2_outer_ms: float = 80.0,
) -> Dict[str, Any]:
    """Write an asymmetric reference or a configurable concentric two-layer body model."""
    import SimpleITK as sitk

    try:
        raw_size = tuple(size)
        if len(raw_size) != 3 or any(isinstance(value, (bool, np.bool_)) or int(value) != value
                                     for value in raw_size):
            raise ValueError
        size = tuple(int(value) for value in raw_size)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("size must contain three integers")
    try:
        spacing_mm = tuple(float(value) for value in spacing_mm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("spacing-mm must contain three positive finite values") from exc
    if any(value < 8 for value in size) or np.prod(size, dtype=np.int64) > 16_000_000:
        raise ValueError("size must contain three integers, each at least 8 and at most 16 million voxels total")
    if len(spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing_mm):
        raise ValueError("spacing-mm must contain three positive finite values")
    if phantom_type not in ("asymmetric", "two_layer"):
        raise ValueError("phantom_type must be 'asymmetric' or 'two_layer'")

    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ("rho.nii.gz", "t1.nii.gz", "t2.nii.gz", "phantom_config.json")
    destinations = [output / name for name in names]
    existing = [str(path) for path in destinations if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite existing files: " + ", ".join(existing))

    nx, ny, nz = size
    dx, dy, dz = spacing_mm
    x = (np.arange(nx, dtype=np.float32) - (nx - 1) / 2) * dx
    y = (np.arange(ny, dtype=np.float32) - (ny - 1) / 2) * dy
    z = (np.arange(nz, dtype=np.float32) - (nz - 1) / 2) * dz
    x, y, z = x[None, None, :], y[None, :, None], z[:, None, None]
    fx, fy, fz = nx * dx, ny * dy, nz * dz

    rho = np.zeros((nz, ny, nx), dtype=np.float32)
    t1 = np.zeros_like(rho)
    t2 = np.zeros_like(rho)
    tissue_values = {}
    if phantom_type == "asymmetric":
        main = (((x + .12 * fx) / (.38 * fx)) ** 2
                + ((y - .04 * fy) / (.33 * fy)) ** 2
                + ((z + .03 * fz) / (.40 * fz)) ** 2) <= 1
        marker = (((x - .22 * fx) / (.12 * fx)) ** 2
                  + ((y + .18 * fy) / (.15 * fy)) ** 2
                  + ((z - .13 * fz) / (.19 * fz)) ** 2) <= 1
        rho[main], t1[main], t2[main] = 70.0, 900.0, 80.0
        rho[marker], t1[marker], t2[marker] = 110.0, 1200.0, 110.0
        tissue_values = {
            "body": {"rho_percent": 70.0, "t1_ms": 900.0, "t2_ms": 80.0},
            "marker": {"rho_percent": 110.0, "t1_ms": 1200.0, "t2_ms": 110.0},
        }
    else:
        dimensions = np.asarray(size, dtype=np.float64) * np.asarray(spacing_mm, dtype=np.float64)
        max_radius = float(np.min(dimensions) / 2.0)
        values = {
            "inner_radius_mm": inner_radius_mm, "outer_radius_mm": outer_radius_mm,
            "rho_inner_percent": rho_inner_percent, "rho_outer_percent": rho_outer_percent,
            "t1_inner_ms": t1_inner_ms, "t1_outer_ms": t1_outer_ms,
            "t2_inner_ms": t2_inner_ms, "t2_outer_ms": t2_outer_ms,
        }
        for name, value in values.items():
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a finite number")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            values[name] = value
        inner_radius_mm, outer_radius_mm = values["inner_radius_mm"], values["outer_radius_mm"]
        rho_inner_percent, rho_outer_percent = values["rho_inner_percent"], values["rho_outer_percent"]
        t1_inner_ms, t1_outer_ms = values["t1_inner_ms"], values["t1_outer_ms"]
        t2_inner_ms, t2_outer_ms = values["t2_inner_ms"], values["t2_outer_ms"]
        if inner_radius_mm <= 0 or outer_radius_mm <= inner_radius_mm or outer_radius_mm > max_radius:
            raise ValueError(f"radii must satisfy 0 < inner < outer <= {max_radius:g} mm (half the smallest FOV)")
        if rho_inner_percent < 0 or rho_outer_percent < 0:
            raise ValueError("proton-density values must be non-negative")
        if min(t1_inner_ms, t1_outer_ms, t2_inner_ms, t2_outer_ms) <= 0:
            raise ValueError("T1 and T2 values must be positive")
        radius_squared = x * x + y * y + z * z
        outer = radius_squared <= outer_radius_mm ** 2
        inner = radius_squared <= inner_radius_mm ** 2
        shell = outer & ~inner
        if not inner.any() or not shell.any():
            raise ValueError("the selected size, spacing and radii must include voxels in both layers")
        rho[shell], t1[shell], t2[shell] = rho_outer_percent, t1_outer_ms, t2_outer_ms
        rho[inner], t1[inner], t2[inner] = rho_inner_percent, t1_inner_ms, t2_inner_ms
        tissue_values = {
            "inner": {"rho_percent": rho_inner_percent, "t1_ms": t1_inner_ms, "t2_ms": t2_inner_ms},
            "outer": {"rho_percent": rho_outer_percent, "t1_ms": t1_outer_ms, "t2_ms": t2_outer_ms},
        }

    temporary = Path(tempfile.mkdtemp(prefix=".camrie-phantom-", dir=output))
    try:
        for name, array in (("rho.nii.gz", rho), ("t1.nii.gz", t1), ("t2.nii.gz", t2)):
            image = sitk.GetImageFromArray(array)
            image.SetSpacing(spacing_mm)
            image.SetOrigin(tuple(-((n - 1) / 2) * d for n, d in zip(size, spacing_mm)))
            sitk.WriteImage(image, str(temporary / name), useCompression=True)
        metadata = {
            "phantom_type": phantom_type,
            "size_xyz": list(size),
            "spacing_mm_xyz": list(spacing_mm),
            "origin_lps_mm": [-(n - 1) * d / 2 for n, d in zip(size, spacing_mm)],
            "units": {"rho": "percent", "t1": "ms", "t2": "ms"},
            "tissue_values": tissue_values,
            "geometry_mm": (
                {"inner_radius": inner_radius_mm, "outer_radius": outer_radius_mm}
                if phantom_type == "two_layer" else None
            ),
            "files": {name: str(output / name) for name in names[:3]},
        }
        (temporary / names[3]).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name, destination in zip(names, destinations):
            replace_file(temporary / name, destination)
    finally:
        shutil.rmtree(temporary)
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="directory for rho/t1/t2 maps and phantom_config.json")
    parser.add_argument("--size", type=int, nargs=3, default=(32, 32, 32), metavar=("NX", "NY", "NZ"))
    parser.add_argument("--spacing-mm", type=float, nargs=3, default=(2.0, 2.0, 2.0),
                        metavar=("DX", "DY", "DZ"))
    parser.add_argument("--phantom-type", choices=("asymmetric", "two-layer"), default="asymmetric",
                        help="asymmetric orientation reference or concentric two-layer phantom")
    parser.add_argument("--inner-radius-mm", type=float, default=12.0)
    parser.add_argument("--outer-radius-mm", type=float, default=24.0)
    parser.add_argument("--rho-inner-percent", type=float, default=110.0)
    parser.add_argument("--rho-outer-percent", type=float, default=70.0)
    parser.add_argument("--t1-inner-ms", type=float, default=1200.0)
    parser.add_argument("--t1-outer-ms", type=float, default=900.0)
    parser.add_argument("--t2-inner-ms", type=float, default=110.0)
    parser.add_argument("--t2-outer-ms", type=float, default=80.0)
    parser.add_argument("--overwrite", action="store_true", help="replace only the four named generator outputs")
    args = parser.parse_args(argv)
    print(json.dumps(generate(
        Path(args.output), args.size, args.spacing_mm, args.overwrite,
        phantom_type=args.phantom_type.replace("-", "_"),
        inner_radius_mm=args.inner_radius_mm, outer_radius_mm=args.outer_radius_mm,
        rho_inner_percent=args.rho_inner_percent, rho_outer_percent=args.rho_outer_percent,
        t1_inner_ms=args.t1_inner_ms, t1_outer_ms=args.t1_outer_ms,
        t2_inner_ms=args.t2_inner_ms, t2_outer_ms=args.t2_outer_ms,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
