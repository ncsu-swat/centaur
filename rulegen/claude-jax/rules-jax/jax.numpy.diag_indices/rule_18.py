import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# every axis index from 0 to ndim - 1 must be a valid position, so ndim must be positive, and n must not be negative (Rule 18)

rule_18 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_value"] >= 0, And([Implies(i < (v["arg2_value"] - 1 + 1), And(i >= 0, i < v["arg2_value"])) for i in range(6)]))) if n else
          And(v["arg1_value"] >= 0, And([Implies(i < (v["arg2_value"] - 1 + 1), And(i >= 0, i < v["arg2_value"])) for i in range(6)])))
)

def rule_18_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)):
            return False
        if not (isinstance(arg2, (int, np.integer)) and not isinstance(arg2, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')
        arg2_value = Int('arg2_value')

        # Value assignments
        solver.add(arg1_value == int(arg1))
        solver.add(arg2_value == int(arg2))

        # Constraints for rule 18
        rule_18(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_18(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value']}, neg)
