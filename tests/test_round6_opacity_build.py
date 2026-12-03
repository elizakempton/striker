"""Round-6 checks of building opacities and clouds from their inputs."""
import logging

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.atmosphere import rm_clouds
from striker.opacity import chimera
from striker.opacity import table


class _Chem:
    """A chemistry table stand-in: abundance by column name."""

    def __init__(self, **abundance):
        self.abundance = {k: np.full((2, 3), v) for k, v in abundance.items()}


def test_fastchem_names_are_found():
    """Checks 'H2O' is looked up as given first, then as 'H2O1'."""
    assert chimera.chem_abundance_for_species('H2O', _Chem(H2O=1e-3))[0,
                                                                      0] == 1e-3
    assert chimera.chem_abundance_for_species('H2O',
                                              _Chem(H2O1=2e-3))[0, 0] == 2e-3
    with pytest.raises(KeyError, match='tried'):
        chimera.chem_abundance_for_species('XYZ', _Chem(H2O=1e-3))


def test_rayleigh_with_fastchem_names():
    """Checks Rayleigh scattering counts H2O under either column name."""
    T, P, lam = np.array([1000.0, 1500.0]), np.array([1e3, 1e4,
                                                      1e5]), np.array([1e-6])

    class Chem:
        """Abundance grids on (P, T)."""

        def __init__(self, **ab):
            self.abundance = {k: np.full((3, 2), v) for k, v in ab.items()}

    a = chimera.rayleigh_opacity(lam, P, T, Chem(H2=0.85, He=0.15, H2O1=0.05))
    b = chimera.rayleigh_opacity(lam, P, T, Chem(H2=0.85, He=0.15, H2O=0.05))
    c = chimera.rayleigh_opacity(lam, P, T, Chem(H2=0.85, He=0.15))
    np.testing.assert_allclose(a, b, rtol=1e-15)
    assert np.all(b > c)


def test_from_dat_rejects_empty_and_duplicate_species():
    """Checks from_dat's species with clear errors (before any file)."""
    with pytest.raises(ValueError, match='at least one species'):
        table.OpacityTable.from_dat({}, 'cia.dat', 'chem.dat')
    with pytest.raises(ValueError, match='twice'):
        table.OpacityTable.from_dat(
            {
                'H2O': 'opacH2O.dat',
                'H2O1': 'opacH2O.dat'
            }, 'cia.dat', 'chem.dat')


def test_duplicate_cloud_warns(caplog):
    """Checks the same cloud given twice warns."""
    deck = clouds.gray_deck(1e-2)
    with caplog.at_level(logging.WARNING, logger='striker'):
        clouds.as_list([deck, deck])
    assert 'more than once' in caplog.text


def test_cloud_remap_conserves_column_tau():
    """Checks the conservative remap keeps each column's optical depth."""
    rng = np.random.default_rng(1)
    nlev = 20
    z_nat = np.sort(rng.uniform(0, 1e6, (2, 3, nlev)), axis=-1)[..., ::-1]
    z_nat = z_nat + np.arange(nlev)[::-1] * 1e3  # strictly descending
    dz = np.empty_like(z_nat)
    dz[..., 1:] = z_nat[..., :-1] - z_nat[..., 1:]
    dz[..., 0] = 0.5 * (z_nat[..., 0] - z_nat[..., 1])
    tau = rng.uniform(0, 1, z_nat.shape)
    tau[..., :3] = 0.0
    zq = np.linspace(z_nat[..., 0].max() + 1e4, z_nat[..., -1].min() - 1e4, 7)
    # pylint: disable-next=protected-access
    kap = rm_clouds._conservative_remap(tau, z_nat, dz, zq)
    h = zq[0] - zq[1]
    np.testing.assert_allclose(kap.sum(-1) * h, tau.sum(-1), rtol=1e-12)
