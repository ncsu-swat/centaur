import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# window size must be a multiple of 60 in a bounded range (Rule 148)

rule_148 = lambda s, v, n=False: (
    s.add(Not(Or([And(i < (100 + 1), v["arg1_value"] == 60 * i) for i in range(6)])) if n else
          Or([And(i < (100 + 1), v["arg1_value"] == 60 * i) for i in range(6)]))
)

def rule_148_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 148
        rule_148(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_148(solver, {'arg1_value': arg1['value']}, neg)
