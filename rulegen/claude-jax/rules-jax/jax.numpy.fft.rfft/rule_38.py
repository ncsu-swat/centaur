import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# n is non-zero, and for odd n the output length (n+1 (Rule 38)

rule_38 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_value"] != 0, v["arg1_value"] > 0), (If(v["arg1_value"] % 2 == 1, (v["arg1_value"] + 1) / 2 >= 1, True)))) if n else
          And(And(v["arg1_value"] != 0, v["arg1_value"] > 0), (If(v["arg1_value"] % 2 == 1, (v["arg1_value"] + 1) / 2 >= 1, True))))
)

def rule_38_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 38
        rule_38(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_38(solver, {'arg1_value': arg1['value']}, neg)
