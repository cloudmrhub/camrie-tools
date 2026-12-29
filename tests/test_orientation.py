"""Asymmetric phantom discrimination and optional real acquisition-grid orientation validation."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Grid deliberately matches the CAMRIE local test phantom so isocentre and
# geometry handling behave identically.
NX = NY = 137
NZ = 27
DX = DY = 1.98529052734375
DZ = 1.923076868057251
ORIGIN = (-135.0, -135.0, -25.0)

# right triangle, vertices (-55,-45) (+55,-45) (-55,+55)
_TRI = dict(x0=-55.0, x1=55.0, y0=-45.0, y1=55.0)
_TRI_TISSUE = (0.50, 1000.0, 70.0)          # pd, t1_ms, t2_ms
_MARKERS = [                                 # cx, cy, r, pd, t1_ms, t2_ms
    (34.0, -33.0, 11.0, 1.00, 600.0, 105.0),
    (-38.0, 36.0, 16.0, 0.78, 1500.0, 42.0),
]

MAX_SELF_SIMILARITY = 0.70


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation, 1.0 for identical layouts."""
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def chiral_slice() -> np.ndarray:
    """The 2-D proton-density layout, array order (y, x)."""
    x = ORIGIN[0] + np.arange(NX) * DX
    y = ORIGIN[1] + np.arange(NY) * DY
    Y, X = np.meshgrid(y, x, indexing="ij")

    u = (X - _TRI["x0"]) / (_TRI["x1"] - _TRI["x0"])
    v = (Y - _TRI["y0"]) / (_TRI["y1"] - _TRI["y0"])
    rho = np.zeros((NY, NX), np.float32)
    rho[(u >= 0) & (v >= 0) & (u + v <= 1.0)] = _TRI_TISSUE[0]
    for cx, cy, r, pd, _t1, _t2 in _MARKERS:
        rho[((X - cx) ** 2 + (Y - cy) ** 2) <= r ** 2] = pd
    return rho


def build_chiral_phantom(out_dir: Path) -> Path:
    """Write rho/t1/t2 NIfTI of the chiral phantom into out_dir."""
    import SimpleITK as sitk

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x = ORIGIN[0] + np.arange(NX) * DX
    y = ORIGIN[1] + np.arange(NY) * DY
    Y, X = np.meshgrid(y, x, indexing="ij")

    u = (X - _TRI["x0"]) / (_TRI["x1"] - _TRI["x0"])
    v = (Y - _TRI["y0"]) / (_TRI["y1"] - _TRI["y0"])
    tri = (u >= 0) & (v >= 0) & (u + v <= 1.0)

    rho2 = np.zeros((NY, NX), np.float32)
    t12 = np.zeros((NY, NX), np.float32)
    t22 = np.zeros((NY, NX), np.float32)
    rho2[tri], t12[tri], t22[tri] = _TRI_TISSUE
    for cx, cy, r, pd, t1, t2 in _MARKERS:
        m = ((X - cx) ** 2 + (Y - cy) ** 2) <= r ** 2
        rho2[m], t12[m], t22[m] = pd, t1, t2

    zc = ORIGIN[2] + np.arange(NZ) * DZ
    slab = np.abs(zc) <= 20.0
    vols = {}
    for name, plane in (("rho", rho2), ("t1", t12), ("t2", t22)):
        vol = np.zeros((NZ, NY, NX), np.float32)
        vol[slab] = plane
        vols[name] = vol

    for name, vol in vols.items():
        img = sitk.GetImageFromArray(vol)
        img.SetSpacing((DX, DY, DZ))
        img.SetOrigin(ORIGIN)
        sitk.WriteImage(img, str(out_dir / f"{name}.nii"))
    return out_dir


class ChiralPhantomTests(unittest.TestCase):
    def test_phantom_can_actually_discriminate_flips(self) -> None:
        """A phantom is useless for orientation tests if it is flip-symmetric.

        An earlier four-disc design failed here: flipping y only moved small
        satellites while a large central disc dominated, leaving a 0.003 NCC
        margin. Assert real discriminating power instead of assuming it.
        """
        rho = chiral_slice()
        for label, flipped in (
            ("flipud (phase)", rho[::-1, :]),
            ("fliplr (readout)", rho[:, ::-1]),
            ("both", rho[::-1, ::-1]),
        ):
            with self.subTest(flip=label):
                self.assertLess(
                    ncc(rho, flipped), MAX_SELF_SIMILARITY,
                    f"phantom too symmetric under {label} to detect that flip")








@unittest.skipUnless(
    os.environ.get("CAMRIE_RUN_ORIENTATION") == "1",
    "set CAMRIE_RUN_ORIENTATION=1 to run the end-to-end orientation check "
    "(requires Julia and KomaInterface)")
class EndToEndOrientationTests(unittest.TestCase):
    """Check the reconstructed acquisition grid against independently resampled body data."""

    def test_reconstruction_matches_input_orientation(self) -> None:
        import tempfile

        import SimpleITK as sitk

        from camrie_tools.pipeline import run_pipeline
        from camrie_tools.sequence import sequence_path

        seq = Path(sequence_path("PD-Weighted_Spin_Echo.seq"))
        if not seq.exists():
            self.skipTest("bundled .seq sequence missing")

        with tempfile.TemporaryDirectory(prefix="camrie_orient_") as tmp:
            tmp = Path(tmp)
            phantom = build_chiral_phantom(tmp / "phantom")
            out = tmp / "out"
            out.mkdir()

            rho_img = sitk.ReadImage(str(phantom / "rho.nii"))
            size = np.array(rho_img.GetSize())
            origin = np.array(rho_img.GetOrigin())
            spacing = np.array(rho_img.GetSpacing())
            direction = np.array(rho_img.GetDirection()).reshape(3, 3)
            iso = origin + direction @ ((size - 1) / 2.0 * spacing)

            run_pipeline(
                rho_path=str(phantom / "rho.nii"),
                t1_path=str(phantom / "t1.nii"),
                t2_path=str(phantom / "t2.nii"),
                sequence_file=str(seq), output_dir=str(out),
                isocenter_mm=iso, slice_normal=[0, 0, 1], num_slices=1,
                slice_gap_mm=0.0,
                b0=1.5, n_threads=4, parallel_slices=1,
                apply_hamming=True,
                debug=True,
            )

            output_image = sitk.ReadImage(str(out / "reconstruction.nii.gz"))
            vol = sitk.GetArrayFromImage(output_image)
            reference = sitk.Resample(rho_img, output_image, sitk.Transform(), sitk.sitkLinear, 0.0)
            ref, got = sitk.GetArrayFromImage(reference)[0], vol[0]
            scores = {
                "identity": ncc(ref, got),
                "flipud": ncc(ref, got[::-1, :]),
                "fliplr": ncc(ref, got[:, ::-1]),
                "both": ncc(ref, got[::-1, ::-1]),
            }
            best = max(scores, key=scores.get)
            self.assertEqual(
                best, "identity",
                f"reconstruction is {best}-transformed relative to the input; "
                f"scores={ {k: round(v, 4) for k, v in scores.items()} }")


if __name__ == "__main__":
    unittest.main()
