import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a complex tensor must be at most 2D, any other dtype must have rank at most 4 (Rule 83)

rule_83 = lambda s, v, n=False: (
    s.add(Not(If(And(9 <= v["arg1_dtype"], v["arg1_dtype"] <= 10), v["arg1_ndim"] <= 2, v["arg1_ndim"] <= 4)) if n else
          If(And(9 <= v["arg1_dtype"], v["arg1_dtype"] <= 10), v["arg1_ndim"] <= 2, v["arg1_ndim"] <= 4))
)

def rule_83_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_dtype = Int('arg1_dtype')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))

        # Constraints for rule 83
        rule_83(solver, {'arg1_ndim': arg1_ndim, 'arg1_dtype': arg1_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_83(solver, {'arg1_ndim': arg1['ndim'], 'arg1_dtype': arg1['dtype']}, neg)
