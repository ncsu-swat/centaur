import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# scalar integer dividend with a tensor divisor: the dividend fits in int32 and the tensor has at least one dimension (Rule 18)

rule_18 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_value"] >= -2147483648, v["arg1_value"] <= 2147483647), v["arg2_ndim"] >= 1)) if n else
          And(And(v["arg1_value"] >= -2147483648, v["arg1_value"] <= 2147483647), v["arg2_ndim"] >= 1))
)

def rule_18_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)):
            return False
        if not isinstance(arg2, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')
        arg2_ndim = Int('arg2_ndim')

        # Value assignments
        solver.add(arg1_value == int(arg1))
        solver.add(arg2_ndim == arg2.ndim)

        # Constraints for rule 18
        rule_18(solver, {'arg1_value': arg1_value, 'arg2_ndim': arg2_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_18(solver, {'arg1_value': arg1['value'], 'arg2_ndim': arg2['ndim']}, neg)
