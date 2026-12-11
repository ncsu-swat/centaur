import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# the offset k lies in a small symmetric window around the main diagonal, with the bound written as 0 - 10 (Rule 53)

rule_53 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_value"] >= 0 - 10, v["arg1_value"] <= 10)) if n else
          And(v["arg1_value"] >= 0 - 10, v["arg1_value"] <= 10))
)

def rule_53_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 53
        rule_53(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_53(solver, {'arg1_value': arg1['value']}, neg)
