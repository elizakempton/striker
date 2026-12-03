"""The line-of-sight velocity around the limb, as seen in transit."""
import matplotlib.pyplot as plt
import numpy as np

from striker.plotting import style
from striker.rt import doppler
from striker.rt import fast_transit

M_PER_KM = 1e3


def limb_velocities(atm,
                    phase=0.0,
                    *,
                    wind=True,
                    rotation=True,
                    rotation_period_days=None):
    """Returns the radial velocity at the two limbs, on the atmosphere's grid.

    Radial velocity is positive AWAY from the observer (redshift): the
    opposite sign of doppler.line_of_sight_velocity and the spectra code's
    v_los (positive toward the observer).

    The fields are sampled at each limb's centre longitude (linear between
    the two neighbouring columns), and projected as the spectra project them
    (fast_transit.los_velocity).

    Args:
        atm: A gcm.Atmosphere.
        phase: Orbital phase [deg]; the limbs are at 90 - phase (east) and
            270 - phase (west).
        wind: Include the winds.
        rotation: Include the planet's rotation.
        rotation_period_days: Rotation period [days]; default from
            atm.meta['omega'] (as read_rm sets it).

    Returns:
        (east, west): each (nlat, ntau) radial velocity [m/s], positive away
        from the observer (redshifted).

    Raises:
        ValueError: If phase is not a single number, rotation is on and there
            is no rotation period, or atm.meta has no r_bottom (the radius of
            the grid's bottom).
    """
    phase = _single_phase(phase)
    r_bottom = atm.meta.get('r_bottom')
    if r_bottom is None:
        raise ValueError(
            "the limb velocities need the planet's radius: atm.meta"
            "['r_bottom'] (the radius of the grid's bottom [m]) is not set "
            '(read_rm sets it from fort.7 RADEA, read_tp_table from '
            'r_planet); set it, e.g. atm.meta["r_bottom"] = 7e7')
    p_rot = doppler.resolve_rotation_period(rotation_period_days, atm.meta,
                                            rotation)
    east_centre, west_centre = fast_transit.limb_centers(phase)
    kw = dict(phase=phase,
              p_rot=p_rot,
              wind=wind,
              rotation=rotation,
              r_bottom=float(r_bottom))
    return (_radial_velocity_at(atm, east_centre, **kw),
            _radial_velocity_at(atm, west_centre, **kw))


def _single_phase(phase):
    """Returns phase as a float, or raises if it is not a single number."""
    if np.ndim(phase) != 0:
        raise ValueError('one phase at a time: got phase of shape '
                         f'{np.shape(phase)} (call once per phase)')
    return float(phase)


def _radial_velocity_at(atm, centre, *, phase, p_rot, wind, rotation, r_bottom):
    """Returns the (nlat, ntau) radial velocity [m/s] at one longitude.

    The fields are linear between the two columns around the longitude.
    Positive is away from the observer (fast_transit.los_velocity is
    positive toward it).
    """
    m, m_next, f = fast_transit.lon_bracket(np.asarray(atm.lon, float), centre)

    def at_limb(field):
        """Samples an (nlat, nlon, ntau) field at the longitude."""
        field = np.asarray(field, float)
        return (1.0 - f) * field[:, m] + f * field[:, m_next]

    toward = fast_transit.los_velocity(at_limb(atm.vel_ew),
                                       at_limb(atm.vel_ns),
                                       centre,
                                       np.asarray(atm.lat, float)[:, None],
                                       np.asarray(atm.z, float)[None, :],
                                       r_bottom,
                                       p_rot,
                                       phase,
                                       wind=wind,
                                       rotation=rotation)
    return -np.asarray(toward, float)


def _edges(centres, lo=None, hi=None):
    """Returns cell edges around ascending centres, clipped to [lo, hi].

    A single centre gets the whole [lo, hi] range if both are given, else
    +-1 around it.
    """
    centres = np.asarray(centres, float).ravel()
    if centres.size == 1:
        c = float(centres[0])
        if lo is not None and hi is not None:
            return np.array([lo, hi], float)
        return np.clip(np.array([c - 1.0, c + 1.0]),
                       lo if lo is not None else -np.inf,
                       hi if hi is not None else np.inf)
    mid = 0.5 * (centres[1:] + centres[:-1])
    edges = np.concatenate([[2 * centres[0] - mid[0]], mid,
                            [2 * centres[-1] - mid[-1]]])
    return np.clip(edges, lo if lo is not None else -np.inf,
                   hi if hi is not None else np.inf)


@style.styled
def limb_velocity(atm,
                  phase=0.0,
                  ax=None,
                  *,
                  wind=True,
                  rotation=True,
                  rotation_period_days=None,
                  vmax_kms=None,
                  cmap='RdBu_r',
                  colorbar=True,
                  core_fraction=0.5):
    """Draws the radial velocity around the limb, as seen in transit.

    A polar plot: angle is latitude around each limb and radius is altitude,
    with the east limb on the left and the west limb on the right, meeting
    at the poles. Red is moving away from the observer (redshift), blue
    toward it. The planet below the grid is drawn as a grey disc. One panel
    per call: for a grid of phases or models, pass polar Axes from
    plt.subplots(..., subplot_kw=dict(projection='polar')).

    Args:
        atm: A gcm.Atmosphere.
        phase: Orbital phase [deg].
        ax: A polar Matplotlib Axes to draw on; a new figure is made if None.
        wind: Include the winds.
        rotation: Include the planet's rotation.
        rotation_period_days: Rotation period [days]; default from
            atm.meta['omega'].
        vmax_kms: Colour limit [km/s], symmetric about 0; default the largest
            speed.
        cmap: Colormap name (diverging; red for positive).
        colorbar: Whether to add a colorbar.
        core_fraction: Radius of the grey disc for the planet below the grid,
            as a fraction of the grid's height (it is not to scale: the
            atmosphere is a thin shell).

    Returns:
        A (fig, ax) tuple.

    Raises:
        ValueError: If ax is not a polar Axes, rotation is on and there is
            no rotation period, or atm.meta has no r_bottom.
    """
    phase = _single_phase(phase)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5),
                               subplot_kw=dict(projection='polar'))
    else:
        fig = ax.figure
        if ax.name != 'polar':
            raise ValueError('limb_velocity needs a polar Axes '
                             "(subplot_kw=dict(projection='polar'))")
    east, west = limb_velocities(atm,
                                 phase,
                                 wind=wind,
                                 rotation=rotation,
                                 rotation_period_days=rotation_period_days)
    east_kms, west_kms = east / M_PER_KM, west / M_PER_KM
    if vmax_kms is None:
        vmax_kms = float(max(np.abs(east_kms).max(), np.abs(west_kms).max()))
        vmax_kms = vmax_kms if vmax_kms > 0 else 1.0
    z_km = np.asarray(atm.z, float) / M_PER_KM  # descending, top first
    # Radius = altitude above a grey disc for the planet below the grid.
    core = core_fraction * z_km.max()
    r_edges = core + _edges(z_km[::-1], lo=0.0)
    lat_edges = np.radians(_edges(atm.lat, -90.0, 90.0))
    kw = dict(cmap=cmap, vmin=-vmax_kms, vmax=vmax_kms, shading='flat')
    # West limb: angle = latitude (right half); east limb: 180 deg - latitude
    # (left half), so the two meet at the poles.
    image = ax.pcolormesh(lat_edges, r_edges, west_kms[:, ::-1].T, **kw)
    ax.pcolormesh(np.pi - lat_edges[::-1], r_edges, east_kms[::-1, ::-1].T,
                  **kw)
    ax.fill_between(np.linspace(0, 2 * np.pi, 200), 0.0, core, color='0.6')
    ax.set_ylim(0.0, core + z_km.max())
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['W limb', 'N', 'E limb', 'S'])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f'phase {phase:g} deg', pad=12)
    if colorbar:
        fig.colorbar(image,
                     ax=ax,
                     pad=0.1,
                     shrink=0.8,
                     extend='both',
                     label='radial velocity [km/s] (+ = away, redshift)')
    return fig, ax
