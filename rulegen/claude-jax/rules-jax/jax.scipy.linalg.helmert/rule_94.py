import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# n as int or float is a whole number in the range 1 to 2048 (Rule 94)

rule_94 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_value"] % 1 == 0, v["arg1_value"] >= 1), v["arg1_value"] <= 2048)) if n else
          And(And(v["arg1_value"] % 1 == 0, v["arg1_value"] >= 1), v["arg1_value"] <= 2048))
)

def rule_94_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, (float, np.floating))):
            return False

        # Variable declarations
        solver = Solver()

        # Value assignments

        # Constraints for rule 94
        rule_94(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_94(solver, {'arg1_value': arg1['value']}, neg)
