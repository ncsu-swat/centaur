import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# tensor x2 must not be complex, and its values should lie in [0, 1] when scalar x1 is zero (Rule 16)

rule_16 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg2_dtype"] != 9, v["arg2_dtype"] != 10), (If(v["arg1_value"] == 0, And(Select(v["arg2_range"], 0) >= 0, Select(v["arg2_range"], 1) <= 1), True)))) if n else
          And(And(v["arg2_dtype"] != 9, v["arg2_dtype"] != 10), (If(v["arg1_value"] == 0, And(Select(v["arg2_range"], 0) >= 0, Select(v["arg2_range"], 1) <= 1), True))))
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
        arg2_range = Array('arg2_range', IntSort(), IntSort())

        # Value assignments
        solver.add(arg2_dtype == list_of_available_dtypes.index(arg2.dtype))
        arg2_range = Store(arg2_range, 0, int(np.min(arg2)))
        arg2_range = Store(arg2_range, 1, int(np.max(arg2)))

        # Constraints for rule 16
        rule_16(solver, {'arg1_value': arg1_value, 'arg2_range': arg2_range, 'arg2_dtype': arg2_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_16(solver, {'arg1_value': arg1['value'], 'arg2_range': arg2['range'], 'arg2_dtype': arg2['dtype']}, neg)
