import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# when the accuracy mode is "highest", the tensor must have a dtype of at least float32, index 7 or above (Rule 8)

rule_8 = lambda s, v, n=False: (
    s.add(Not(If(v["arg2_value"] == 37, And(7 <= v["arg1_dtype"], v["arg1_dtype"] <= 10), And(6 <= v["arg1_dtype"], v["arg1_dtype"] <= 10))) if n else
          If(v["arg2_value"] == 37, And(7 <= v["arg1_dtype"], v["arg1_dtype"] <= 10), And(6 <= v["arg1_dtype"], v["arg1_dtype"] <= 10)))
)

def rule_8_func(arg1, arg2, solver=None, neg=False):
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
        arg1_dtype = Int('arg1_dtype')
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Value assignments
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))
        solver.add(arg2_value == list_of_string_values_jax.index(arg2))

        # Constraints for rule 8
        rule_8(solver, {'arg1_dtype': arg1_dtype, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_8(solver, {'arg1_dtype': arg1['dtype'], 'arg2_value': arg2['value']}, neg)
