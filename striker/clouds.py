"""Short name for striker.atmosphere.clouds.

Both `import striker.clouds` and `from striker import clouds` work. On
import this module puts striker.atmosphere.clouds in its place, so the two names
are the same module object (one copy of its state; monkeypatching either
name patches both, and pickles name the full module).
"""
import sys

from striker.atmosphere import clouds as _canonical

sys.modules[__name__] = _canonical
