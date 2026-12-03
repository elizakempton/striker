"""`python -m striker`: the logo, the version, and what JAX will run on."""
import jax

import striker
from striker import _logo

if __name__ == '__main__':
    _logo.logo()
    print(f'striker {striker.__version__}, JAX {jax.__version__} '
          f'on {jax.default_backend()} ({len(jax.devices())} device(s))')
