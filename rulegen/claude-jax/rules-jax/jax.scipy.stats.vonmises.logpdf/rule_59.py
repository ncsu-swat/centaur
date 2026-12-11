import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# scalar x is within [-π, π] and kappa is non-negative, with x near zero when kappa is large (Rule 59)

rule_59 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg2_value"] >= 0, v["arg1_value"] >= -3.14159265), v["arg1_value"] <= 3.14159265), (If(v["arg2_value"] > 1000, And(v["arg1_value"] > -1, v["arg1_value"] < 1), True)))) if n else
          And(And(And(v["arg2_value"] >= 0, v["arg1_value"] >= -3.14159265), v["arg1_value"] <= 3.14159265), (If(v["arg2_value"] > 1000, And(v["arg1_value"] > -1, v["arg1_value"] < 1), True))))
)

def rule_59_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False
        if not isinstance(arg2, (float, np.floating)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')
        arg2_value = Real('arg2_value')

        # Value assignments
        solver.add(arg1_value == arg1)
        solver.add(arg2_value == arg2)

        # Constraints for rule 59
        rule_59(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_59(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value']}, neg)
