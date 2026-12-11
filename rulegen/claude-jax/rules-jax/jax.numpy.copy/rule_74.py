import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a tensor with a bool or int dtype must not have a negative first axis size, and order is a valid-like mode string or "none" (Rule 74)

rule_74 = lambda s, v, n=False: (
    s.add(Not(And((If(And(v["arg1_dtype"] <= 5, v["arg1_ndim"] >= 1), Select(v["arg1_shape"], 0) >= 0, True)), (Or(Or(v["arg2_value"] == 5, v["arg2_value"] == 20), v["arg2_value"] == 19)))) if n else
          And((If(And(v["arg1_dtype"] <= 5, v["arg1_ndim"] >= 1), Select(v["arg1_shape"], 0) >= 0, True)), (Or(Or(v["arg2_value"] == 5, v["arg2_value"] == 20), v["arg2_value"] == 19))))
)

def rule_74_func(arg1, arg2, solver=None, neg=False):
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
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg1_dtype = Int('arg1_dtype')
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Constraints for rule 74
        rule_74(solver, {'arg1_ndim': arg1_ndim, 'arg1_shape': arg1_shape, 'arg1_dtype': arg1_dtype, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_74(solver, {'arg1_ndim': arg1['ndim'], 'arg1_shape': arg1['shape'], 'arg1_dtype': arg1['dtype'], 'arg2_value': arg2['value']}, neg)
