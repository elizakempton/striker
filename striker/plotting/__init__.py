"""Quick-look plots of a gcm.Atmosphere.

The Atmosphere is the dataclass that spectra.transmission takes. Typical use:

    from striker import plotting
    # T and winds on the 1 mbar surface, limbs marked.
    plotting.map_at_pressure(atm, 1e-3)
    # Equatorial T-P profiles at the limbs, substellar and antistellar points.
    plotting.tp_profiles(atm)
    # log10 H2O mixing ratio on the 10 mbar surface, from a chemistry table.
    plotting.abundance_map(atm, 'chem.dat', 'H2O', pressure_bar=1e-2)
    # Radial velocity around the limb in transit (winds + rotation).
    plotting.limb_velocity(atm, phase=0)
    # A spectra.Contribution (leave-one-out contribution function).
    plotting.contribution(c)

Longitudes follow the GCM: substellar point at 0, east (evening) limb at
90 - phase, west (morning) limb at 270 - phase, as in spectra.transmission.

Style: all of these plots share one matplotlib style file,
striker/plotting/striker.mplstyle (its path is plotting.STYLE). Edit that file
to change how every striker figure looks; it starts with commented-out
examples grouped by section. Each plotting function draws inside the style
for the duration of the call only, so the plots are styled even if you never
ask for it, and your global matplotlib settings are left unchanged. To use
the style for your own figures as well::

    plotting.use_style()           # for the rest of the session
    with plotting.style_context():  # or just for this block
        fig, ax = plt.subplots()

To use another style instead (a .mplstyle path or a matplotlib style name),
call plotting.set_style(path_or_name), or set the environment variable
STRIKER_MPLSTYLE before plotting; plotting.set_style(None) goes back to the
default. Settings read when a figure is saved (savefig.*) apply to saves made
after use_style() or inside style_context().
"""
from striker.plotting import contribution_plots
from striker.plotting import gcm_maps
from striker.plotting import limb_plots
from striker.plotting import style

map_at_pressure = gcm_maps.map_at_pressure
tp_profiles = gcm_maps.tp_profiles
field_on_pressure = gcm_maps.field_on_pressure
abundance_map = gcm_maps.abundance_map
limb_velocity = limb_plots.limb_velocity
limb_velocities = limb_plots.limb_velocities
contribution = contribution_plots.contribution

STYLE = style.STYLE
set_style = style.set_style
get_style = style.get_style
use_style = style.use_style
style_context = style.style_context

__all__ = [
    'map_at_pressure', 'tp_profiles', 'field_on_pressure', 'abundance_map',
    'limb_velocity', 'limb_velocities', 'contribution', 'STYLE', 'set_style',
    'get_style', 'use_style', 'style_context'
]
