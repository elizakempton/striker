"""Tests for the opacity lookup's wavelength bracketing."""
import jax.numpy as jnp
import numpy as np

from striker.opacity import lookup as ol


def test_ln_uniform_bracket_matches_binary_search():
    """Checks the ln-uniform arithmetic bracket equals the binary search's.

    This holds both in range and out of it.
    """
    rng = np.random.default_rng(0)
    lam = np.exp(np.linspace(np.log(2.3e-6), np.log(2.32e-6), 3001))
    lnw = np.log(lam)
    d = lnw[1] - lnw[0]
    q = np.concatenate([
        np.exp(rng.uniform(lnw[0] - 5 * d, lnw[-1] + 5 * d, 200000)), lam,
        lam * (1 + 1e-12)
    ])
    for dt in (np.float64, np.float32):
        g, qq = jnp.asarray(lam, dt), jnp.asarray(q, dt)
        searched = np.asarray(ol.bracket(g, qq))
        # pylint: disable-next=protected-access
        arithmetic = np.asarray(ol._bracket_ln_uniform(g, qq))
        assert np.array_equal(searched, arithmetic)
