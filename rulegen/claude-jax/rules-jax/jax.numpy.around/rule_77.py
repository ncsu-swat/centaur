import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# an integer-typed tensor uses decimals of at most 0, a float16 tensor at most 2, other dtypes at most 10 (Rule 77)

rule_77 = lambda s, v, n=False: (
    s.add(Not(If(And(v["arg1_dtype"] >= 1, v["arg1_dtype"] <= 5), v["arg2_value"] <= 0, If(v["arg1_dtype"] == 6, v["arg2_value"] <= 2, v["arg2_value"] <= 10))) if n else
          If(And(v["arg1_dtype"] >= 1, v["arg1_dtype"] <= 5), v["arg2_value"] <= 0, If(v["arg1_dtype"] == 6, v["arg2_value"] <= 2, v["arg2_value"] <= 10)))
)

def rule_77_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not (isinstance(arg2, (int, np.integer)) and not isinstance(arg2, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_dtype = Int('arg1_dtype')
        arg2_value = Int('arg2_value')

        # Value assignments
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))
        solver.add(arg2_value == int(arg2))

        # Constraints for rule 77
        rule_77(solver, {'arg1_dtype': arg1_dtype, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_77(solver, {'arg1_dtype': arg1['dtype'], 'arg2_value': arg2['value']}, neg)
