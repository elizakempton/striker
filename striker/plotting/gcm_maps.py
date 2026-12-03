"""Maps and profiles of a gcm.Atmosphere.

Pressures are taken in bar here; the Atmosphere stores Pa.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from striker.atmosphere import gcm
from striker.opacity import chimera
from striker.plotting import style
from striker.utils import constants
from striker.utils import interp
from striker.utils import log

PA_PER_BAR = constants.PA_PER_BAR
_logger = log.get_logger(__name__)

_LABELS = {
    'temperature': ('T [K]', 'inferno'),
    'vel_ew': ('eastward wind [m/s]', 'RdBu_r'),
    'vel_ns': ('northward wind [m/s]', 'RdBu_r'),
    'wind_speed': ('wind speed [m/s]', 'viridis'),
}


def _field(atm, name):
    """Returns the named Atmosphere field, or the derived 'wind_speed'."""
    if name == 'wind_speed':
        return np.hypot(atm.vel_ew, atm.vel_ns)
    return np.asarray(getattr(atm, name))


def _check_pressure(pressure_bar):
    """Returns pressure_bar as a float, or raises if it is not one > 0."""
    if np.ndim(pressure_bar) != 0:
        raise ValueError('pressure_bar must be a single pressure [bar], got '
                         f'shape {np.shape(pressure_bar)}')
    pressure_bar = float(pressure_bar)
    if not np.isfinite(pressure_bar) or pressure_bar <= 0:
        raise ValueError(
            f'pressure_bar must be finite and > 0 [bar], got {pressure_bar}')
    return pressure_bar


def field_on_pressure(atm, field, pressure_bar, outside='nan', _warn=True):
    """Interpolates a 3D field onto an isobar.

    The interpolation is linear in ln P within each (lat, lon) column.

    Args:
        atm: A gcm.Atmosphere.
        field: An (nlat, nlon, ntau) array, or the name of an Atmosphere field
            or 'wind_speed'.
        pressure_bar: The isobar's pressure [bar], > 0.
        outside: What columns that don't reach the isobar (it is above their
            top or below their bottom) get: 'nan' (default; a warning gives
            the fraction of such columns) or 'clamp' (their nearest end
            value, silently).

    Returns:
        An (nlat, nlon) array of the field's values on the isobar.

    Raises:
        ValueError: If pressure_bar is not a single finite pressure > 0, or
            outside is not 'nan' or 'clamp'.
    """
    pressure_bar = _check_pressure(pressure_bar)
    if outside not in ('nan', 'clamp'):
        raise ValueError(f"outside must be 'nan' or 'clamp', got {outside!r}")
    x = _field(atm, field) if isinstance(field, str) else np.asarray(field)
    lnp = np.log(np.asarray(atm.pressure, float))
    target = np.log(pressure_bar * PA_PER_BAR)
    # np.interp needs ascending abscissae.
    if lnp[0, 0, 0] > lnp[0, 0, -1]:
        lnp, x = lnp[..., ::-1], x[..., ::-1]
    values = interp.interp_columns(lnp, [target], x)[0][..., 0]
    if outside == 'nan':
        # A relative tolerance, so the grid's own top or bottom isobar counts
        # as inside.
        tol = 1e-9 * max(1.0, abs(target))
        off = (target < lnp[..., 0] - tol) | (target > lnp[..., -1] + tol)
        if off.any():
            values = np.where(off, np.nan, values)
        if off.any() and _warn:
            above = int(np.sum(target < lnp[..., 0] - tol))
            _logger.warning(
                '%g bar is outside %.0f%% of the columns (%d above their top, '
                '%d below their bottom; the grid spans %.3g to %.3g bar): '
                'those columns are left blank (NaN). Pass outside="clamp" '
                'to show their nearest value instead.', pressure_bar,
                100.0 * off.mean(), above,
                int(off.sum()) - above,
                np.exp(lnp[..., 0].min()) / PA_PER_BAR,
                np.exp(lnp[..., -1].max()) / PA_PER_BAR)
    return values


def _limb_longitudes(lon, phase):
    """Returns the (east, west) limb longitudes at phase.

    They are placed on the grid's own branch [lon[0], lon[0] + 360).
    """
    lon0 = float(np.asarray(lon)[0])
    return tuple(
        lon0 + ((c - lon0) % 360.0) for c in ((90.0 - phase), (270.0 - phase)))


def _centered(lon):
    """Maps longitudes onto [-180, 180), with the substellar point at 0.

    Args:
        lon: (nlon,) grid longitudes [deg].

    Returns:
        (centered, order): the centered longitudes in ascending order, and the
        column order that sorts the grid's columns that way.
    """
    wrapped = (np.asarray(lon, float) + 180.0) % 360.0 - 180.0
    order = np.argsort(wrapped, kind='stable')
    return wrapped[order], order


def _finite_max(x, default=0.0):
    """Returns the largest finite value of x, or default if there is none."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else default


def _nice_speed(speed):
    """Rounds a wind speed [m/s] down to 1, 2 or 5 times a power of ten."""
    if not np.isfinite(speed) or speed <= 0:
        return 1.0
    power = 10.0**np.floor(np.log10(speed))
    for step in (5.0, 2.0, 1.0):
        if step * power <= speed:
            return step * power
    return power


def _speed_label(speed):
    """Formats a wind speed [m/s] for the arrow key."""
    if speed >= 1e3:
        return f'{speed / 1e3:g} km/s'
    return f'{speed:g} m/s'


def _lat_limits(lat):
    """Returns the map's latitude range: the grid's, or +-1 deg for one row."""
    lat = np.asarray(lat, float)
    lo, hi = float(lat.min()), float(lat.max())
    return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)


@style.styled
def map_at_pressure(atm,
                    pressure_bar=1e-3,
                    field='temperature',
                    winds=True,
                    phase=0.0,
                    ax=None,
                    wind_stride=(4, 6),
                    cmap=None,
                    colorbar=True,
                    check_substellar=True,
                    colorbar_label=None,
                    outside='nan',
                    **pcolormesh_kw):
    """Draws a latitude-longitude map of one field on an isobar.

    The map is centred on the substellar point (longitude 0, which striker
    assumes is the substellar longitude), with longitudes from -180 to 180.
    Wind arrows are overplotted with a key giving their speed scale, and the
    two limbs are marked.

    Args:
        atm: A gcm.Atmosphere.
        pressure_bar: Isobar [bar] (default 1 mbar).
        field: 'temperature' (default), 'vel_ew', 'vel_ns', 'wind_speed', or
            an (nlat, nlon, ntau) array.
        winds: Whether to overplot (u, v) arrows on that isobar.
        phase: Orbital phase [deg]; the limbs are drawn at 90 - phase (east)
            and 270 - phase (west).
        ax: Matplotlib Axes to draw on; a new figure is made if None.
        wind_stride: (lat, lon) spacing, in grid points, between wind arrows.
        cmap: Colormap name; defaults to one chosen for the field.
        colorbar: Whether to add a colorbar.
        check_substellar: Whether to warn (gcm.check_substellar) if the
            atmosphere's hot spot is far from longitude 0, i.e. the
            substellar point may not be at 0 as striker assumes.
        colorbar_label: The colorbar's label; default one for the field.
        outside: Columns the isobar misses: 'nan' (default; left blank,
            with a warning) or 'clamp' (their nearest end value); see
            field_on_pressure.
        **pcolormesh_kw: Extra keyword arguments passed to ax.pcolormesh.

    Returns:
        A (fig, ax) tuple.

    Raises:
        ValueError: If pressure_bar is not a single pressure > 0, or phase is
            not a single number.
    """
    pressure_bar = _check_pressure(pressure_bar)
    if np.ndim(phase) != 0:
        raise ValueError('map_at_pressure draws one phase; got phase of '
                         f'shape {np.shape(phase)} (call it once per phase)')
    phase = float(phase)
    if ax is None:
        # Constrained layout keeps the axis labels and the colorbar inside
        # the figure.
        fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    else:
        fig = ax.figure
    label, default_cmap = _LABELS.get(field, ('', 'viridis')) if isinstance(
        field, str) else ('', 'viridis')
    if check_substellar:
        gcm.check_substellar(atm)
    lon, order = _centered(atm.lon)
    values = field_on_pressure(atm, field, pressure_bar, outside)[:, order]
    kw = dict(shading='auto', cmap=cmap or default_cmap)
    # Diverging fields are centred on zero (NaN cells ignored).
    if kw['cmap'] == 'RdBu_r' and 'vmin' not in pcolormesh_kw:
        vmax = _finite_max(np.abs(values))
        vmax = vmax if vmax > 0 else 1.0
        kw.update(vmin=-vmax, vmax=vmax)
    kw.update(pcolormesh_kw)
    im = ax.pcolormesh(lon, atm.lat, values, **kw)

    if winds:
        # The isobar's coverage was reported with the field above.
        u = field_on_pressure(atm, 'vel_ew', pressure_bar, outside,
                              _warn=False)[:, order]
        v = field_on_pressure(atm, 'vel_ns', pressure_bar, outside,
                              _warn=False)[:, order]
        sl = (slice(None, None,
                    wind_stride[0]), slice(None, None, wind_stride[1]))
        fastest = _finite_max(np.hypot(u[sl], v[sl]))
        # No arrows (and no key) for an atmosphere without winds.
        if fastest > 0:
            arrows = ax.quiver(lon[sl[1]],
                               np.asarray(atm.lat)[sl[0]],
                               u[sl],
                               v[sl],
                               color='w',
                               alpha=0.7)
            # The key, above the top right corner of the map: an arrow of a
            # round speed near the fastest plotted wind.
            key_speed = _nice_speed(fastest)
            ax.quiverkey(arrows,
                         0.97,
                         1.08,
                         key_speed,
                         _speed_label(key_speed),
                         labelpos='W',
                         coordinates='axes',
                         color='k',
                         fontproperties={'size': 8})

    # The substellar point.
    ax.plot(0.0, 0.0, marker='*', ms=10, color='w', mec='k', mew=0.6)
    for limb, name in zip(_limb_longitudes(atm.lon, phase), ('east', 'west')):
        # On the centred [-180, 180) axis.
        x = (limb + 180.0) % 360.0 - 180.0
        ax.axvline(x, color='c', ls='--', lw=1)
        ax.text(x,
                1.01,
                name,
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='bottom',
                color='c',
                fontsize=8)
    if pressure_bar < 0.1:
        pressure_label = f'{pressure_bar * 1e3:g} mbar'
    else:
        pressure_label = f'{pressure_bar:g} bar'
    ax.set(xlabel='longitude [deg] (substellar = 0)',
           ylabel='latitude [deg]',
           xlim=(-180.0, 180.0),
           xticks=np.arange(-180, 181, 90),
           ylim=_lat_limits(atm.lat))
    # Left-aligned, leaving the top right corner to the wind key.
    ax.set_title(f'{pressure_label}; dashed: limbs at phase {phase:g} deg',
                 pad=14,
                 loc='left')
    if colorbar:
        fig.colorbar(im,
                     ax=ax,
                     label=label if colorbar_label is None else colorbar_label)
    return fig, ax


@style.styled
def tp_profiles(atm, lat=0.0, phase=0.0, longitudes=None, ax=None):
    """Plots T-P profiles along one latitude.

    The profiles are taken from the grid row nearest to lat. By default they
    are at the east and west limbs at the given phase, the substellar point
    and the antistellar point.

    Args:
        atm: A gcm.Atmosphere.
        lat: Latitude [deg]; the nearest grid row is used.
        phase: Orbital phase [deg], which sets the default limb longitudes.
        longitudes: Optional {label: lon_deg} dict to choose your own
            longitudes; each is matched to the nearest grid column.
        ax: Matplotlib Axes to draw on; a new figure is made if None.

    Returns:
        A (fig, ax) tuple.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
    else:
        fig = ax.figure
    lon = np.asarray(atm.lon, float)
    lon0 = lon[0]
    if longitudes is None:
        east, west = _limb_longitudes(lon, phase)
        longitudes = {
            'east limb': east,
            'west limb': west,
            'substellar': 0.0,
            'antistellar': 180.0
        }
    il = int(np.argmin(np.abs(np.asarray(atm.lat) - lat)))
    for name, target in longitudes.items():
        t = lon0 + ((target - lon0) % 360.0)
        # Periodic distance to each column.
        dist = np.abs((lon - t + 180.0) % 360.0 - 180.0)
        im = int(np.argmin(dist))
        ax.plot(atm.temperature[il, im],
                atm.pressure[il, im] / PA_PER_BAR,
                label=f'{name} ({lon[im]:g} deg)')
    ax.set(xlabel='T [K]',
           ylabel='P [bar]',
           yscale='log',
           title=f'latitude {atm.lat[il]:.1f} deg')
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    return fig, ax


@style.styled
def abundance_map(atm,
                  chem,
                  species,
                  pressure_bar=1e-3,
                  winds=False,
                  ax=None,
                  cmap='viridis',
                  vmin=None,
                  vmax=None,
                  **map_kw):
    """Maps a species' equilibrium abundance on an isobar.

    The abundance at every cell of the atmosphere comes from a chemistry
    table (opacity.chimera.abundance_at: log abundance, bilinear in log P
    and T), so it follows the 3D temperature field. Drawn like
    map_at_pressure: centred on the substellar point, limbs marked.

    Args:
        atm: A gcm.Atmosphere.
        chem: A chemistry table: its path, or an opacity.chimera.Chem (the
            format of OpacityTable.from_dat's chem_file).
        species: Molecule name ('H2O', 'CO', 'CH4', ...) or a column of the
            table.
        pressure_bar: Isobar [bar].
        winds: Whether to overplot wind arrows.
        ax: Matplotlib Axes to draw on; a new figure is made if None.
        cmap: Colormap name.
        vmin: Lower colour limit [log10 mixing ratio]; default the minimum.
        vmax: Upper colour limit [log10 mixing ratio]; default the maximum.
        **map_kw: Passed on to map_at_pressure (phase, wind_stride,
            colorbar, ...).

    Returns:
        A (fig, ax) tuple.
    """
    if isinstance(chem, (str, os.PathLike)):
        chem = chimera.Chem(chem)
    mixing_ratio = chimera.abundance_at(chem, species, atm.temperature,
                                        atm.pressure)
    return map_at_pressure(atm,
                           pressure_bar,
                           field=np.log10(mixing_ratio),
                           winds=winds,
                           ax=ax,
                           cmap=cmap,
                           vmin=vmin,
                           vmax=vmax,
                           colorbar_label=f'log$_{{10}}$ {species} mixing '
                           'ratio',
                           **map_kw)
