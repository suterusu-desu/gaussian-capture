import numpy as np

from gaussian_capture.cutout import coverage, cut_out


def test_solid_subject_changes_its_backdrop():
    v, u = np.mgrid[:200, :200] + 0.5
    alpha = (60.5 - np.hypot(u - 100, v - 105)).clip(0, 1)[..., None]
    skin = np.array([0.62, 0.48, 0.38]) + 0.05 * np.sin(v / 9)[..., None]
    plate = 0.8 - 0.02 * (v / 200)[..., None]
    photo = (255 * (alpha * skin + (1 - alpha) * plate)).round().astype("u1")
    photo[95:110, 95:110] = 204  # a highlight as pale as the backdrop
    found, _ = coverage(photo)
    assert np.abs(found - alpha[..., 0]).max() < 0.25
    assert np.abs(found - alpha[..., 0]).mean() < 0.002
    dark = np.array([0.15, 0.16, 0.18])
    out = cut_out(photo[None], dark)[0] / 255
    truth = alpha * skin + (1 - alpha) * dark
    truth[95:110, 95:110] = 0.8
    assert np.abs(out - truth).mean() < 0.003
    assert np.abs(out[0, 0] - dark).max() < 0.003
