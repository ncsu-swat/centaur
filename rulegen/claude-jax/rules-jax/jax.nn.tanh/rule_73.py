import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# float input has an absolute value of at least 0.01 and at most 7 (Rule 73)

rule_73 = lambda s, v, n=False: (
    s.add(Not(Or((And(v["arg1_value"] >= 0.01, v["arg1_value"] <= 7)), (And(v["arg1_value"] <= -0.01, v["arg1_value"] >= -7)))) if n else
          Or((And(v["arg1_value"] >= 0.01, v["arg1_value"] <= 7)), (And(v["arg1_value"] <= -0.01, v["arg1_value"] >= -7))))
)

def rule_73_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')

        # Value assignments
        solver.add(arg1_value == arg1)

        # Constraints for rule 73
        rule_73(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_73(solver, {'arg1_value': arg1['value']}, neg)
