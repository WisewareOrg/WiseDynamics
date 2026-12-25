"""`Vehicle.write_run_file`: one HDF5 file, read back with h5py directly."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from wise_dynamics.basilisk import ImuSpacecraft, Vehicle


def test_datasets_and_attrs_round_trip_as_float64_with_units(tmp_path: Path) -> None:
    """Datasets read back as float64 with their units, and root attributes as written.

    Args:
        tmp_path: The test's own temporary directory.
    """
    path = tmp_path / "session" / "nested" / "run_0000.h5"
    ImuSpacecraft().write_run_file(
        path,
        {
            "t_s": (np.arange(3), "s"),
            "truth/r_N": (np.ones((3, 3)) * 7e6, "m"),
        },
        {"case": 0, "draw_gyro_bias_P_rad_s": np.array([0.1, 0.2, -0.3])},
    )

    with h5py.File(path, "r") as written:
        assert written["t_s"].dtype == np.float64
        assert np.array_equal(written["t_s"][:], [0.0, 1.0, 2.0])
        assert written["t_s"].attrs["units"] == "s"
        assert written["truth/r_N"].shape == (3, 3)
        assert written["truth/r_N"].attrs["units"] == "m"
        assert written.attrs["case"] == 0
        assert np.array_equal(written.attrs["draw_gyro_bias_P_rad_s"], [0.1, 0.2, -0.3])


def test_the_vehicle_base_class_cannot_be_built() -> None:
    """`Vehicle` itself is abstract: building it raises, so no vehicle is flown with a method missing."""
    with pytest.raises(TypeError, match="abstract"):
        Vehicle()  # ty: ignore[abstract-class-instantiation]


def test_the_default_finish_returns_the_captured_datasets_as_they_are() -> None:
    """`Vehicle.finish`, which a vehicle overrides to change what the recorders captured, changes nothing."""
    captured = {"t_s": (np.arange(3), "s")}

    finished = Vehicle.finish(ImuSpacecraft(), captured)

    assert finished == captured
    assert finished is not captured, "finish returned the mapping it was given"


def test_a_run_file_is_written_once(tmp_path: Path) -> None:
    """A second write to the same path is refused.

    Args:
        tmp_path: The test's own temporary directory.
    """
    vehicle = ImuSpacecraft()
    vehicle.write_run_file(tmp_path / "run_0000.h5", {"t_s": (np.zeros(1), "s")})
    with pytest.raises(FileExistsError):
        vehicle.write_run_file(tmp_path / "run_0000.h5", {"t_s": (np.zeros(1), "s")})


def test_a_failed_write_leaves_no_file(tmp_path: Path) -> None:
    """A write that fails part-way removes its file, and the path stays writable.

    Args:
        tmp_path: The test's own temporary directory.
    """
    vehicle = ImuSpacecraft()
    path = tmp_path / "run_0000.h5"
    with pytest.raises(TypeError):
        vehicle.write_run_file(path, {"t_s": (np.zeros(1), "s")}, {"bad": None})
    assert not path.exists()
    vehicle.write_run_file(path, {"t_s": (np.zeros(1), "s")})
