from m2a.scoring.rhythm import onset_f1
from m2a.scoring.combine import combine_scores


def test_onset_f1_degrades_monotonically_with_shift() -> None:
    ref = [0.0, 0.5, 1.0, 1.5, 2.0]
    exact = onset_f1(ref, ref, tolerance_s=0.05)
    shifted = onset_f1(ref, [t + 0.1 for t in ref], tolerance_s=0.05)
    assert exact == 1.0
    assert shifted < exact


def test_hard_floor_rejects_bad_rhythm() -> None:
    card = combine_scores(
        rhythm=0.4,
        note=0.95,
        clap=0.95,
        ref=0.95,
        weights={"rhythm": 0.25, "note": 0.25, "clap": 0.25, "ref": 0.25},
        rhythm_floor=0.75,
        note_floor=0.70,
    )
    assert card.rejected is True
    assert card.total == -1.0
