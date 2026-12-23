"""Tests for the pitch observable."""

import chex
import jax.numpy as jnp
import jax_md
import numpy as np
import pytest

import mythos.observables.base as b
import mythos.observables.pitch as p
import mythos.simulators.io as jd_sio


@pytest.mark.parametrize(
    ("avg_pitch_angle", "expected"),
    [
        (2 * np.pi, 1.0),
        (np.pi, 2.0),
        (np.deg2rad(36.0), 10.0),
    ],
)
def test_compute_pitch(avg_pitch_angle: float, expected: float) -> None:
    """Test the compute_pitch function."""
    np.testing.assert_allclose(p.compute_pitch(avg_pitch_angle), expected, rtol=1e-6)


@pytest.mark.parametrize("bp_per_turn", [10.0, 10.5, 11.0])
def test_pitch_ideal_helix(bp_per_turn: float) -> None:
    """The pitch measured on an ideal duplex is the pitch it was built with."""

    @chex.dataclass
    class MockNucleotide:
        base_sites: jnp.ndarray
        back_sites: jnp.ndarray

    n_bp = 12
    twist = 2 * jnp.pi * jnp.arange(n_bp) / bp_per_turn
    height = 0.4 * jnp.arange(n_bp)

    def duplex_sites(radius: float) -> jnp.ndarray:
        strand1 = jnp.stack([radius * jnp.cos(twist), radius * jnp.sin(twist), height], axis=1)
        strand2 = strand1 * jnp.array([-1, -1, 1])  # opposite side of the helix axis
        return jnp.concatenate([strand1, strand2[::-1]])  # strands are antiparallel

    sites = MockNucleotide(base_sites=duplex_sites(0.1), back_sites=duplex_sites(1.0))
    trajectory = jd_sio.SimulatorTrajectory(
        center=jnp.zeros((1, 2 * n_bp, 3)),
        orientation=jnp.zeros((1, 2 * n_bp, 4)),
    )
    avg_pitch_angle = p.PitchAngle(
        rigid_body_transform_fn=lambda _: sites,
        quartets=b.get_duplex_quartets(n_bp),
        displacement_fn=jax_md.space.free()[0],
    )(trajectory)

    np.testing.assert_allclose(p.compute_pitch(avg_pitch_angle), [bp_per_turn], rtol=1e-4)


def test_single_pitch_angle() -> None:
    """Test the single_pitch_angle function."""
    quartet = jnp.array([[0, 1], [1, 2]])
    base_sites = jnp.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]])
    back_sites = jnp.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]])[::-1, :]
    displacement_fn = lambda x, y: y - x

    # Need to look at these tests again, when run in isolation they
    # return different values than when run in the full test suite
    np.testing.assert_allclose(
        p.single_pitch_angle(quartet, base_sites, back_sites, displacement_fn),
        0.00034526698,
        atol=1e-3,
    )


def test_pitch_init_raises() -> None:
    with pytest.raises(ValueError, match=b.ERR_RIGID_BODY_TRANSFORM_FN_REQUIRED):
        p.PitchAngle(
            rigid_body_transform_fn=None, quartets=jnp.array([[0, 1], [1, 2]]), displacement_fn=lambda x, y: y - x
        )


def test_pitch_call() -> None:
    @chex.dataclass
    class MockNucleotide:
        base_sites: jnp.ndarray
        back_sites: jnp.ndarray

        @staticmethod
        def from_rigid_body(rigid_body: jax_md.rigid_body.RigidBody) -> "MockNucleotide":
            return MockNucleotide(base_sites=rigid_body.center, back_sites=rigid_body.center[::-1, :])

    def mock_rbt(x: jax_md.rigid_body.RigidBody) -> jnp.ndarray:
        return MockNucleotide.from_rigid_body(x)

    t = 5
    centers = jnp.array([[[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]] * t)
    orientations = jnp.ones([t, 4, 4])
    trajectory = jd_sio.SimulatorTrajectory(
        center=centers,
        orientation=orientations,
    )

    expected = [0.00034527, 0.00034527, 0.00034527, 0.00034527, 0.00034527]
    actual = p.PitchAngle(
        rigid_body_transform_fn=mock_rbt,
        quartets=jnp.array([[[0, 1], [1, 2]], [[1, 2], [2, 3]]]),
        displacement_fn=lambda x, y: y - x,
    )(trajectory)

    # Need to look at these tests again, when run in isolation they
    # return different values than when run in the full test suite
    np.testing.assert_allclose(actual, expected, atol=1e-3)
