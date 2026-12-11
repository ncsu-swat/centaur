import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# float scale must be positive and not exceed 1000 relative to the absolute offset of x from loc (Rule 31)

rule_31 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg3_value"] > 0, v["arg3_value"] <= 1000), (v["arg1_value"] - v["arg2_value"]) * (v["arg1_value"] - v["arg2_value"]) <= 1000000 * v["arg3_value"] * v["arg3_value"])) if n else
          And(And(v["arg3_value"] > 0, v["arg3_value"] <= 1000), (v["arg1_value"] - v["arg2_value"]) * (v["arg1_value"] - v["arg2_value"]) <= 1000000 * v["arg3_value"] * v["arg3_value"]))
)

def rule_31_func(arg1, arg2, arg3, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False
        if not isinstance(arg2, (float, np.floating)):
            return False
        if not isinstance(arg3, (float, np.floating)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')
        arg2_value = Real('arg2_value')
        arg3_value = Real('arg3_value')

        # Value assignments
        solver.add(arg1_value == arg1)
        solver.add(arg2_value == arg2)
        solver.add(arg3_value == arg3)

        # Constraints for rule 31
        rule_31(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value, 'arg3_value': arg3_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_31(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value'], 'arg3_value': arg3['value']}, neg)
