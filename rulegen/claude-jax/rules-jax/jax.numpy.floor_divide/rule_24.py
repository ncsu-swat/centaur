import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# float scalar dividend is within the float16 range, or the tensor divisor has a wider float dtype; the divisor must be real (Rule 24)

rule_24 = lambda s, v, n=False: (
    s.add(Not(And(v["arg2_dtype"] <= 8, (Or((And(v["arg1_value"] >= -65504, v["arg1_value"] <= 65504)), v["arg2_dtype"] >= 7)))) if n else
          And(v["arg2_dtype"] <= 8, (Or((And(v["arg1_value"] >= -65504, v["arg1_value"] <= 65504)), v["arg2_dtype"] >= 7))))
)

def rule_24_func(arg1, arg2, solver=None, neg=False):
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

        # Constraints for rule 24
        rule_24(solver, {'arg1_value': arg1_value, 'arg2_dtype': arg2_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_24(solver, {'arg1_value': arg1['value'], 'arg2_dtype': arg2['dtype']}, neg)
