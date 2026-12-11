import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# scalar x with tensor y: y must have a numeric or bool dtype, and x must be within float32 range (Rule 16)

rule_16 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg2_dtype"] <= 10, v["arg1_value"] >= -340000000000000000000000000000000000000), v["arg1_value"] <= 340000000000000000000000000000000000000)) if n else
          And(And(v["arg2_dtype"] <= 10, v["arg1_value"] >= -340000000000000000000000000000000000000), v["arg1_value"] <= 340000000000000000000000000000000000000))
)

def rule_16_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, (float, np.floating))):
            return False
        if not isinstance(arg2, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg2_dtype = Int('arg2_dtype')

        # Value assignments
        solver.add(arg2_dtype == list_of_available_dtypes.index(arg2.dtype))

        # Constraints for rule 16
        rule_16(solver, {'arg1_value': arg1_value, 'arg2_dtype': arg2_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_16(solver, {'arg1_value': arg1['value'], 'arg2_dtype': arg2['dtype']}, neg)
