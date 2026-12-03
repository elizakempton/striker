"""Short name for striker.atmosphere.gcm.

Both `import striker.gcm` and `from striker import gcm` work. On
import this module puts striker.atmosphere.gcm in its place, so the two names
are the same module object (one copy of its state; monkeypatching either
name patches both, and pickles name the full module).
"""
import sys

from striker.atmosphere import gcm as _canonical

sys.modules[__name__] = _canonical
