"""Plot a leave-one-out contribution function (spectra.Contribution)."""
import matplotlib.pyplot as plt
import numpy as np

from striker.plotting import style


@style.styled
def contribution(c,
                 phase_index=0,
                 ax=None,
                 cmap='viridis',
                 normalized=True,
                 colorbar=True):
    """Plots a spectra.Contribution as wavelength against the removed group.

    Wavelength runs along x. The y axis is the removed group: pressure (log
    scale, increasing downward) for by='level', otherwise latitude or
    longitude [deg] (longitude centred on the substellar point, -180 to
    180, like the maps). Groups with no finite coordinate are left out. The colour is the normalized contribution (each
    wavelength's column sums to 1), or, with normalized=False, the raw change
    in the spectrum (c.delta, in the spectrum's units).

    Args:
        c: A spectra.Contribution.
        phase_index: Which phase to plot, when the contribution has several.
        ax: Matplotlib Axes to draw on; a new figure is made if None.
        cmap: Colormap name.
        normalized: Plot c.normalized if True, else c.delta.
        colorbar: Whether to add a colorbar.

    Returns:
        A (fig, ax) tuple, as the other plotting functions.

    Raises:
        ValueError: If the contribution has no groups or no finite
            coordinates, or phase_index is out of range.
    """
    z = np.asarray(c.normalized if normalized else c.delta)
    if z.ndim == 3:
        nphase = z.shape[1]
        if not -nphase <= phase_index < nphase:
            raise ValueError(f'phase_index {phase_index} is out of range: '
                             f'the contribution has {nphase} phases')
        z = z[:, phase_index]
    if z.shape[0] == 0:
        raise ValueError('the contribution has no groups (delta is empty)')
    if c.by == 'level':
        y, ylabel = (np.asarray(c.pressure_bar, float),
                     'pressure [bar] (median on the level)')
    else:
        coord_name = 'latitude' if c.by == 'lat' else 'longitude'
        y, ylabel = np.asarray(c.coordinate, float), f'{coord_name} [deg]'
        if c.by == 'lon':
            # Centred on the substellar point, as the maps: -180 to 180.
            y = (y + 180.0) % 360.0 - 180.0
            ylabel = 'longitude [deg] (substellar = 0)'
    # Groups without a coordinate (e.g. a level no column reaches) can't be
    # placed on the axis.
    keep = np.isfinite(y)
    if not keep.any():
        raise ValueError(f'no group has a finite {ylabel.split(" [")[0]}')
    order = np.argsort(y[keep], kind='stable')
    y, z = y[keep][order], z[keep][order]
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure
    mesh = ax.pcolormesh(c.wavelength_um, y, z, shading='nearest', cmap=cmap)
    if c.by == 'level':
        ax.set_yscale('log')
        ax.set_ylim(y.max(), y.min())
    ax.set(xlabel='wavelength [um]', ylabel=ylabel)
    phase = _phase_of(c, phase_index)
    if phase is not None:
        ax.set_title(f'phase {phase:g} deg')
    if colorbar:
        if normalized:
            label = 'normalized contribution'
        else:
            label = f'change in {c.meta.get("quantity", "spectrum")}'
        fig.colorbar(mesh, ax=ax, label=label)
    return fig, ax


def _phase_of(c, phase_index):
    """Returns the plotted phase [deg] from c.meta, or None."""
    phase = c.meta.get('phase')
    if phase is None:
        return None
    phase = np.atleast_1d(np.asarray(phase, float))
    if phase.size == 1:
        return float(phase[0])
    if -phase.size <= phase_index < phase.size:
        return float(phase[phase_index])
    return None
