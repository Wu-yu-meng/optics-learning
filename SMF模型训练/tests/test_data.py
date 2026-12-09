import numpy as np

from smf_distill.config import write_json
from legacy.custom_data import TrajectoryDataset
from smf_distill.sampling import random_field


def test_sampling_is_reproducible_and_has_physical_scale():
    settings = dict(bandwidth_thz=[0.1, 1.0], pulse_fwhm_fs=[100, 300], peak_power_w=[2.0, 2.0], chirp=[-1, 1])
    for kind in ("gaussian", "sech", "multipulse", "noise", "cw"):
        a = random_field(np.random.default_rng(3), 1024, 5, settings, kind)
        b = random_field(np.random.default_rng(3), 1024, 5, settings, kind)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.sum(a**2, axis=0).max(), 2, rtol=1e-6)
        assert np.isfinite(a).all()


def test_split_uses_whole_trajectories(tmp_path):
    values = np.arange(4 * 3 * 4 * 16, dtype=np.float32).reshape(4, 3, 4, 16)
    np.save(tmp_path / "trajectories.npy", values)
    np.save(tmp_path / "parameters.npy", np.ones((4, 4), dtype=np.float32))
    write_json(tmp_path / "manifest.json", dict(shape=list(values.shape), splits=dict(train=[2, 0], validation=[1], test=[3])))
    training = TrajectoryDataset(tmp_path, "train", 2)
    testing = TrajectoryDataset(tmp_path, "test", 1)
    np.testing.assert_array_equal(training[0]["x"].numpy(), values[2, 0])
    np.testing.assert_array_equal(training[0]["y"].numpy(), values[2, 1:3])
    assert not set(training.indices) & set(testing.indices)
