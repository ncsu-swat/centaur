import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# series_order is an integer within [0, 30], or a float with no fractional part within the same range (Rule 38)

rule_38 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_value"] % 1 == 0, 0 <= v["arg1_value"]), v["arg1_value"] < 31)) if n else
          And(And(v["arg1_value"] % 1 == 0, 0 <= v["arg1_value"]), v["arg1_value"] < 31))
)

def rule_38_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, (float, np.floating))):
            return False

        # Variable declarations
        solver = Solver()

        # Value assignments

        # Constraints for rule 38
        rule_38(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_38(solver, {'arg1_value': arg1['value']}, neg)
