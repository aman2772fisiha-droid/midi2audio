import numpy as np
from m2a.groove.lattice import requantize_to_lattice
from m2a.scoring.mixfit import evaluate_mixfit


def test_lattice_snap_and_complement() -> None:
    host = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    snapped = requantize_to_lattice([0.4, 4.3], host, mode="snap", max_displacement_16th=1.0)
    assert snapped == [0.0, 4.0]

    comp = requantize_to_lattice([0.0, 4.0], host, mode="complement", max_displacement_16th=1.0)
    assert comp[0] != 0.0


def test_mixfit_thresholds() -> None:
    rep = evaluate_mixfit(
        host_onsets_s=[0.0, 0.5, 1.0],
        cand_onsets_s=[0.0, 0.5, 1.0],
        host_band_energy=np.array([1.0, 0.0, 0.0, 0.0]),
        cand_band_energy=np.array([0.0, 0.0, 1.0, 0.0]),
        host_lufs=-14.0,
        cand_lufs=-15.0,
    )
    assert rep.passed is True
