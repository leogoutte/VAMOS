"""vamos: the Variational Analytic Multi-gaussian Open quantum system Solver.

    from vamos import vamos, destroy, vacuum
    a = destroy(0)
    result = vamos(a + a.dag(), vacuum(), tlist, [a], e_ops=[a])
"""
import jax

jax.config.update("jax_enable_x64", True)

from . import exact, models, observables  # noqa: E402
from .observables import State  # noqa: E402
from .operators import Operator, create, destroy, identity, num  # noqa: E402
from .phasespace import lindblad  # noqa: E402
from .solver import Options, Result, vamos  # noqa: E402
from .states import InitialState, cat, coherent, superposition, vacuum  # noqa: E402

__version__ = "0.1.0"
__all__ = ["vamos", "Options", "Result", "State", "InitialState", "Operator", "destroy", "create", "num", "identity", "lindblad",
           "vacuum", "coherent", "cat", "superposition", "models", "observables", "exact"]
