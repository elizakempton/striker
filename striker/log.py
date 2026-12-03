"""Short name for striker.utils.log.

Both `import striker.log` and `from striker import log` work. On
import this module puts striker.utils.log in its place, so the two names
are the same module object (one copy of its state; monkeypatching either
name patches both, and pickles name the full module).
"""
import sys

from striker.utils import log as _canonical

sys.modules[__name__] = _canonical
