"""striker's logo as text (docs/_static/striker.png is the picture).

Printed by `striker.logo()` and `python -m striker`; never on import, so
scripts, pipelines and worker processes stay quiet.
"""

# A ray striking a banded planet. Plain ASCII, so any terminal shows it.
LOGO = r"""
                    _.-'''''''-._
                 .-'~~~~~~~~~~~~~'-.
               .'==================='.
 >>>>---------/-----------------------\---------->
              |=======================|
              |~~~~~~~~~~~~~~~~~~~~~~~|
              |=======================|
              \~~~~~~~~~~~~~~~~~~~~~~~/
               '.===================.'
                 '-.~~~~~~~~~~~~~.-'
                    `-.._____..-'

              s   t   r   i   k   e   r
"""


def logo(file=None):
    """Prints striker's logo (to stdout, or to an open text file)."""
    print(LOGO, file=file)
