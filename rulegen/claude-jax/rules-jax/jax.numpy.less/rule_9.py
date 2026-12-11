import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a float scalar compared with a float tensor: the tensor dtype must be float16, float32 or float64 (Rule 9)

rule_9 = lambda s, v, n=False: (
    s.add(Not(If(Or(v["arg1_value"] >= 0, v["arg1_value"] < 0), And(v["arg2_dtype"] >= 6, Or(v["arg2_dtype"] <= 8, v["arg2_dtype"] <= 5)), True)) if n else
          If(Or(v["arg1_value"] >= 0, v["arg1_value"] < 0), And(v["arg2_dtype"] >= 6, Or(v["arg2_dtype"] <= 8, v["arg2_dtype"] <= 5)), True))
)

def rule_9_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False
        if not isinstance(arg2, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')
        arg2_dtype = Int('arg2_dtype')

        # Value assignments
        solver.add(arg1_value == arg1)
        solver.add(arg2_dtype == list_of_available_dtypes.index(arg2.dtype))

        # Constraints for rule 9
        rule_9(solver, {'arg1_value': arg1_value, 'arg2_dtype': arg2_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_9(solver, {'arg1_value': arg1['value'], 'arg2_dtype': arg2['dtype']}, neg)
