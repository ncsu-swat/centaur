import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# series_order must not be a boolean and must lie in [0, 30] (Rule 26)

rule_26 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg1_value"] != True, v["arg1_value"] != False), v["arg1_value"] >= 0), v["arg1_value"] <= 30)) if n else
          And(And(And(v["arg1_value"] != True, v["arg1_value"] != False), v["arg1_value"] >= 0), v["arg1_value"] <= 30))
)

def rule_26_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, bool)):
            return False

        # Variable declarations
        solver = Solver()

        # Value assignments

        # Constraints for rule 26
        rule_26(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_26(solver, {'arg1_value': arg1['value']}, neg)
