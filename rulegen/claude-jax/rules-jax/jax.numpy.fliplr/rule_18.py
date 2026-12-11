import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# the input tensor has at least two dimensions, and its total rank is even or at least three, so axis 1 is always present (Rule 18)

rule_18 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_ndim"] >= 2, (Or(v["arg1_ndim"] % 2 == 0, v["arg1_ndim"] >= 3)))) if n else
          And(v["arg1_ndim"] >= 2, (Or(v["arg1_ndim"] % 2 == 0, v["arg1_ndim"] >= 3))))
)

def rule_18_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)

        # Constraints for rule 18
        rule_18(solver, {'arg1_ndim': arg1_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_18(solver, {'arg1_ndim': arg1['ndim']}, neg)
