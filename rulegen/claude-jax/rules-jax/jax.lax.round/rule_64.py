import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# for a scalar x, rounding_method must not be a transform name, and x must be float (Rule 64)

rule_64 = lambda s, v, n=False: (
    s.add(Not(If(v["arg1_ndim"] == 0, And(And(And(v["arg1_dtype"] >= 6, v["arg1_dtype"] <= 8), v["arg2_value"] != 29), v["arg2_value"] != 30), True)) if n else
          If(v["arg1_ndim"] == 0, And(And(And(v["arg1_dtype"] >= 6, v["arg1_dtype"] <= 8), v["arg2_value"] != 29), v["arg2_value"] != 30), True))
)

def rule_64_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not isinstance(arg2, str):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_dtype = Int('arg1_dtype')
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Constraints for rule 64
        rule_64(solver, {'arg1_dtype': arg1_dtype, 'arg1_ndim': arg1_ndim, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_64(solver, {'arg1_dtype': arg1['dtype'], 'arg1_ndim': arg1['ndim'], 'arg2_value': arg2['value']}, neg)
