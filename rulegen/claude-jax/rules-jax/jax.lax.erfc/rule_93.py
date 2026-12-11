import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# boolean scalar is true or false but never an unspecified value (Rule 93)

rule_93 = lambda s, v, n=False: (
    s.add(Not(Or((And(v["arg1_value"] == True, v["arg1_value"] != False)), (And(v["arg1_value"] == False, v["arg1_value"] != True)))) if n else
          Or((And(v["arg1_value"] == True, v["arg1_value"] != False)), (And(v["arg1_value"] == False, v["arg1_value"] != True))))
)

def rule_93_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, bool):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Bool('arg1_value')

        # Value assignments
        solver.add(arg1_value == arg1)

        # Constraints for rule 93
        rule_93(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_93(solver, {'arg1_value': arg1['value']}, neg)
