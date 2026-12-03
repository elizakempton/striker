"""Build the data bundle the tutorials read.

The bundle is ~56 MB (the files that would go on Zenodo):

    tutorial_data/
        HAT-P-12b-1xsol-clear/fort.7, fort.26, fort.50
            RM GCM output (HAT-P-12b, 1x solar, clear)
        HAT-P-12b-1xsol-KCl+ZnS/fort.7, fort.26, fort.50
            the same with Roman & Rauscher KCl and ZnS clouds
        cloud_scattering_data/
            Mie tables (Q_ext, pi0, g) for the cloudy run's species
        opacity_lowres_R1000.npz
            1.0-2.6 um, R = 1000, from the PCA (cortecs) tables
        opacity_hires_R1e6.npz
            2.308-2.314 um, R = 1e6, from CHIMERA-format .dat tables

Each table is an opacity.OpacityTable (total log10 kappa with equilibrium
chemistry baked in) saved with OpacityTable.save. The raw inputs are large
(PCA tables ~1 GB, .dat set ~80 MB per four species) and are not part of the
bundle; point the arguments at your copies:

    python make_tutorial_data.py --gcm-run path/to/HAT-P-12b-1xsol-clear \\
        --pca-dir path/to/pca_tables --pca-wno path/to/ref_wno_nir.npy \\
        --pca-chem path/to/ordered_solar_ext_optical.dat \\
        --dat-dir path/to/SET_3 [--out DIR]

--out defaults to tutorial_data/ next to this script (where the tutorials
and tests look), wherever it is run from.

--dat-dir holds opac{H2O,CO,CH4,NH3}_hires.dat, opacCIA_hires.dat and
eos_solar_doppler_with_el.dat. --cloudy-run adds a cloudy RM run, with
--cloud-dir the full Mie table directory (only the run's species, those with
MOLEF > 0 in its fort.7, are copied). Any part can be skipped by leaving its
arguments out.
"""
import argparse
import os
import shutil
import sys

# Let the script run from a source checkout without installing striker.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..'))

# pylint: disable=wrong-import-position
from striker.atmosphere import gcm
from striker import opacity
from striker.atmosphere import rm_clouds
# pylint: enable=wrong-import-position

LOW_SPECIES = ['H2O', 'CO', 'CH4', 'NH3', 'HCN', 'H2S']
HIGH_SPECIES = ['H2O', 'CO', 'CH4', 'NH3']


def copy_run(run, out):
    """Copies a GCM run's fort.7, fort.26 and fort.50 into out/<run name>/.

    Args:
        run: The RM run directory.
        out: The bundle's output directory.

    Returns:
        The destination directory.
    """
    dest = os.path.join(out, os.path.basename(os.path.normpath(run)))
    os.makedirs(dest, exist_ok=True)
    for f in ('fort.7', 'fort.26', 'fort.50'):
        shutil.copy2(os.path.join(run, f), dest)
    print('GCM run copied to', dest)
    return dest


# The bundle's default place: next to this script, where the tutorials and
# tests (and download_tutorial_data.py) look.
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'tutorial_data')


def main(out=DEFAULT_OUT,
         gcm_run=None,
         pca_dir=None,
         pca_wno=None,
         pca_chem=None,
         dat_dir=None,
         cloudy_run=None,
         cloud_dir=None):
    """Builds whichever parts of the tutorial data bundle are requested.

    Args:
        out: Output directory for the bundle.
        gcm_run: RM run directory with fort.7, fort.26, fort.50.
        pca_dir: Directory of cortecs PCA tables.
        pca_wno: Wavenumber grid of the PCA tables (.npy).
        pca_chem: Equilibrium chemistry table for the PCA species.
        dat_dir: Directory of CHIMERA-format .dat cross sections, CIA and
            chemistry tables.
        cloudy_run: RM run directory with Roman & Rauscher clouds.
        cloud_dir: Directory of Mie tables, needed with cloudy_run.

    Raises:
        SystemExit: If cloudy_run is given without cloud_dir, or pca_dir
            without pca_wno and pca_chem.
    """
    os.makedirs(out, exist_ok=True)
    if gcm_run:
        copy_run(gcm_run, out)

    if cloudy_run:
        if not cloud_dir:
            raise SystemExit('--cloudy-run also needs --cloud-dir')
        copy_run(cloudy_run, out)
        molef = gcm.read_fort7_list(os.path.join(cloudy_run, 'fort.7'), 'MOLEF')
        species = [s for s, m in zip(rm_clouds.CLOUD_SPECIES, molef) if m > 0]
        dest = os.path.join(out, 'cloud_scattering_data')
        os.makedirs(dest, exist_ok=True)
        paths = [
            os.path.join(cloud_dir, f) for f in (
                'pressure_array_for_cloud_scattering_data_in_pascals.txt',
                'wavelength_array_for_cloud_scattering_data_in_microns.txt')
        ]
        paths += [
            rm_clouds.table_path(cloud_dir, s, q)
            for s in species
            for q in ('qext', 'pi0', 'gg')
        ]
        for path in paths:
            shutil.copy2(path, dest)
        print(f'Mie tables for {species} copied to', dest)

    if pca_dir:
        if not (pca_wno and pca_chem):
            raise SystemExit('--pca-dir also needs --pca-wno and --pca-chem')
        low = opacity.OpacityTable.from_pca(pca_dir,
                                            LOW_SPECIES, (1.0, 2.6),
                                            pca_chem,
                                            wno_file=pca_wno,
                                            resolution=1000)
        low.save(os.path.join(out, 'opacity_lowres_R1000.npz'), overwrite=True)
        print('low res:', low.log10_kappa.shape, f'R = {low.resolution:.0f}')

    if dat_dir:
        hi = opacity.OpacityTable.from_dat(
            {
                sp: os.path.join(dat_dir, f'opac{sp}_hires.dat')
                for sp in HIGH_SPECIES
            }, os.path.join(dat_dir, 'opacCIA_hires.dat'),
            os.path.join(dat_dir, 'eos_solar_doppler_with_el.dat'))
        hi.save(os.path.join(out, 'opacity_hires_R1e6.npz'), overwrite=True)
        print('high res:', hi.log10_kappa.shape, f'R = {hi.resolution:.0f}')


def _cli():
    """Parses the command line and runs main."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out',
                    default=DEFAULT_OUT,
                    help='output directory (default: %(default)s)')
    ap.add_argument('--gcm-run',
                    help='RM run directory with fort.7, fort.26, fort.50')
    ap.add_argument('--pca-dir',
                    help=('directory of cortecs PCA tables '
                          '(<sp>_vectors.npy, <sp>_pca_coeffs.npy, ...)'))
    ap.add_argument('--pca-wno',
                    help='wavenumber grid of the PCA tables (.npy)')
    ap.add_argument('--pca-chem',
                    help='equilibrium chemistry table for the PCA species')
    ap.add_argument('--dat-dir',
                    help=('directory of CHIMERA-format .dat cross sections, '
                          'CIA and chemistry tables'))
    ap.add_argument('--cloudy-run',
                    help=('RM run directory with Roman & Rauscher clouds '
                          '(MOLEF > 0 in fort.7)'))
    ap.add_argument('--cloud-dir',
                    help=('directory of Mie tables '
                          '(<species>_wav_qext/pi0/gg.txt and their grids)'))
    a = ap.parse_args()
    if not (a.gcm_run or a.pca_dir or a.dat_dir or a.cloudy_run):
        ap.error('nothing to build: give --gcm-run, --pca-dir, --dat-dir '
                 'and/or --cloudy-run')
    main(a.out, a.gcm_run, a.pca_dir, a.pca_wno, a.pca_chem, a.dat_dir,
         a.cloudy_run, a.cloud_dir)


if __name__ == '__main__':
    _cli()
