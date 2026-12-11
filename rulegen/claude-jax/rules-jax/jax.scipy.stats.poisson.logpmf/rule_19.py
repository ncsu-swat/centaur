import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# if loc is a non-scalar tensor, its rank must not exceed 4; a scalar loc is always allowed (Rule 19)

rule_19 = lambda s, v, n=False: (
    s.add(Not(If(v["arg1_ndim"] > 0, v["arg1_ndim"] <= 4, True)) if n else
          If(v["arg1_ndim"] > 0, v["arg1_ndim"] <= 4, True))
)

def rule_19_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 19
        rule_19(solver, {'arg1_ndim': arg1_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_19(solver, {'arg1_ndim': arg1['ndim']}, neg)
