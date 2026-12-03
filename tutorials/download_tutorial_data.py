"""Downloads the tutorial data bundle (tutorials/tutorial_data/, ~56 MB).

The bundle holds the HAT-P-12b RM GCM runs (clear, and with KCl + ZnS
clouds, with their Mie tables) and the two opacity tables the tutorials and
tests use. It is archived on Zenodo; this script downloads the archive,
checks its SHA-256 checksum, and unpacks it next to this script.

Usage:
  python download_tutorial_data.py            # into tutorials/tutorial_data/
  python download_tutorial_data.py --dest DIR
  python download_tutorial_data.py --force    # replace an existing copy

To build the bundle from raw GCM output and cross sections instead, see
make_tutorial_data.py. To publish a new bundle: from tutorials/, run
  tar czf striker_tutorial_data.tar.gz tutorial_data
  shasum -a 256 striker_tutorial_data.tar.gz
upload the archive to Zenodo, and set ZENODO_DOI, ARCHIVE_URL and
ARCHIVE_SHA256 below. Published Zenodo files can't be changed: to update the
data, publish a new version of the same record and point these three at it
(the version's own DOI; the record's concept DOI, which always resolves to
the newest version, is the one to cite). CI re-downloads automatically,
since its cache key hashes this file.
"""
import argparse
import functools
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

# TODO(release): the Zenodo record is not published yet. Once it is, set
# these three (and the DOI in README.md's Data section).
ZENODO_DOI = '10.5281/zenodo.XXXXXXX'  # TODO(release): the record's DOI
ARCHIVE_URL = ('https://zenodo.org/records/XXXXXXX/files/'  # TODO(release)
               'striker_tutorial_data.tar.gz?download=1')
ARCHIVE_SHA256 = 'REPLACE_WITH_THE_ARCHIVE_SHA256'  # TODO(release)

# The archive unpacks to a single top-level directory of this name.
BUNDLE_NAME = 'tutorial_data'


def _sha256(path):
    """Returns the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(functools.partial(f.read, 1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_members(archive, dest):
    """Yields the archive's members, refusing any that unpack outside dest.

    Args:
        archive: An open tarfile.TarFile.
        dest: The directory being unpacked into.

    Yields:
        tarfile.TarInfo members.

    Raises:
        ValueError: If a member is a link or its path leaves dest.
    """
    root = os.path.realpath(dest)
    for member in archive.getmembers():
        target = os.path.realpath(os.path.join(dest, member.name))
        if member.issym() or member.islnk():
            raise ValueError(f'unexpected link in the archive: {member.name}')
        if os.path.commonpath([root, target]) != root:
            raise ValueError(f'unsafe path in the archive: {member.name}')
        yield member


def download(dest, force=False):
    """Downloads, verifies and unpacks the bundle.

    Args:
        dest: Directory to put tutorial_data/ in.
        force: Replace an existing tutorial_data/.

    Returns:
        The path of the unpacked tutorial_data/ directory.

    Raises:
        SystemExit: If the Zenodo record isn't set yet, the bundle already
            exists (without force), or the checksum doesn't match.
    """
    if 'XXXXXXX' in ARCHIVE_URL or ARCHIVE_SHA256.startswith('REPLACE'):
        raise SystemExit(
            'The tutorial data has not been published on Zenodo yet, so '
            'there is nothing to download (ARCHIVE_URL and ARCHIVE_SHA256 '
            'in this script are still placeholders).\n'
            'Until it is: if you have the raw GCM output and cross-section '
            'tables, build the bundle with make_tutorial_data.py (see its '
            'docstring); otherwise ask the striker developers for a copy of '
            'tutorial_data/ and put it in tutorials/.')
    out = os.path.join(dest, BUNDLE_NAME)
    if os.path.exists(out) and not force:
        raise SystemExit(f'{out} already exists (pass --force to replace it)')
    os.makedirs(dest, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        archive_path = os.path.join(tmp, 'bundle.tar.gz')
        print(f'downloading {ARCHIVE_URL} (DOI {ZENODO_DOI}) ...')
        with urllib.request.urlopen(ARCHIVE_URL) as response, \
                open(archive_path, 'wb') as f:
            shutil.copyfileobj(response, f)
        digest = _sha256(archive_path)
        if digest != ARCHIVE_SHA256:
            raise SystemExit(f'checksum mismatch: got {digest}, expected '
                             f'{ARCHIVE_SHA256}; the download is corrupt '
                             'or the record changed')
        with tarfile.open(archive_path) as archive:
            archive.extractall(tmp, members=_safe_members(archive, tmp))
        if os.path.exists(out):
            shutil.rmtree(out)
        shutil.move(os.path.join(tmp, BUNDLE_NAME), out)
    print('tutorial data in', out)
    return out


def _cli():
    """Parses the command line and runs download()."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--dest',
                        default=os.path.dirname(os.path.abspath(__file__)),
                        help='directory to put tutorial_data/ in '
                        '(default: next to this script)')
    parser.add_argument('--force',
                        action='store_true',
                        help='replace an existing tutorial_data/')
    args = parser.parse_args()
    download(args.dest, force=args.force)


if __name__ == '__main__':
    sys.exit(_cli())
