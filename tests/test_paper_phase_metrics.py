"""Offline controls for the phase analysis in the bilingual manuscripts."""
import numpy as np
import pytest

from paper.current.reanalyse import clock, phase_metrics


def test_progress_removes_pure_time_redistribution_but_keeps_time_effect():
    t = np.linspace(0, 1, 20001)
    edges = np.array([0., .25, .6, 1.])
    outcomes = []
    for timing in [(-1, 0), (1, 0)]:
        u = clock(t, timing)
        # A quasistatic force linear in progress, with a constant moment.
        raw = np.column_stack((u, np.full_like(u, 2.)))
        row = phase_metrics(t, raw, np.ones(t.size, bool), t, u, edges, .001)
        expected = np.sqrt(np.diff(edges**3) / (3*np.diff(edges)))
        np.testing.assert_allclose(row["progress_rms"][:, 0], expected, atol=1e-7)
        np.testing.assert_allclose(row["time_rms"][:, 1], 2.)
        np.testing.assert_allclose(row["peak"], (1., 2.))
        outcomes.append(row["whole_rms"][0])
    assert outcomes[0] > outcomes[1]


def test_nonuniform_samples_and_interpolated_phase_boundaries_preserve_raw_peaks():
    # The peak at .49 s is absent from the coarse reference schedule.
    t = np.array([-.1, .1, .3, .49, .5, .8, 1.1])
    raw = np.ones((len(t), 2))
    raw[3] = [11., 7.]
    row = phase_metrics(t, raw, np.ones(len(t), bool), [0, .5, 1], [0, .5, 1],
                        [0, .25, .75, 1], .31)
    np.testing.assert_allclose(row["peak"], [11., 7.])
    np.testing.assert_allclose(row["phase_duration"], [.25, .5, .25])
    np.testing.assert_allclose(row["progress_rms"], row["time_rms"])
    np.testing.assert_allclose(row["whole_rms"]**2,
                               row["phase_duration"] @ (row["time_rms"]**2))


@pytest.mark.parametrize("problem", ["gap", "invalid", "missing_left", "reversal", "duplicate_phase", "negative"])
def test_incomplete_load_or_ambiguous_progress_is_rejected(problem):
    t = np.linspace(0., 1., 101)
    valid = np.ones(len(t), bool)
    y = np.ones((len(t), 2))
    edges = np.array([0., .23, .7, 1.])
    u = np.array([0., .5, 1.])
    if problem == "gap":
        t, y, valid = [np.delete(a, 23, axis=0) for a in (t, y, valid)]
    elif problem == "invalid":
        valid[70] = False
    elif problem == "missing_left":
        t += .005
    elif problem == "reversal":
        u[1] = 1.01
    elif problem == "duplicate_phase":
        edges[1] = edges[2]
    else:
        y[9, 1] = -.2
    with pytest.raises(ValueError):
        phase_metrics(t, y, valid, [0., .5, 1.], u, edges, .015)
