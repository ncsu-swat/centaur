import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# window size is at least 3 and not divisible by 2 or at least 10 (Rule 82)

rule_82 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_value"] >= 3, (Or(v["arg1_value"] % 2 == 1, v["arg1_value"] >= 10)))) if n else
          And(v["arg1_value"] >= 3, (Or(v["arg1_value"] % 2 == 1, v["arg1_value"] >= 10))))
)

def rule_82_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')

        # Value assignments
        solver.add(arg1_value == int(arg1))

        # Constraints for rule 82
        rule_82(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_82(solver, {'arg1_value': arg1['value']}, neg)
