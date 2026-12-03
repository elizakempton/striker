"""Short name for striker.atmosphere.rm_clouds.

Both `import striker.rm_clouds` and `from striker import rm_clouds` work. On
import this module puts striker.atmosphere.rm_clouds in its place, so the two
names are the same module object (one copy of its state; monkeypatching
either name patches both, and pickles name the full module).
"""
import sys

from striker.atmosphere import rm_clouds as _canonical

sys.modules[__name__] = _canonical
