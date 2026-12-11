import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# inplace must be False and mode must be valid when both are given (Rule 27)

rule_27 = lambda s, v, n=False: (
    s.add(Not(And(v["arg2_value"] == False, (Or(Or(Or(v["arg1_value"] == 34, v["arg1_value"] == 36), v["arg1_value"] == 35), v["arg1_value"] == 33)))) if n else
          And(v["arg2_value"] == False, (Or(Or(Or(v["arg1_value"] == 34, v["arg1_value"] == 36), v["arg1_value"] == 35), v["arg1_value"] == 33))))
)

def rule_27_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, str):
            return False
        if not isinstance(arg2, bool):
            return False

        # Variable declarations
        solver = Solver()
        solver.add(arg1_value == list_of_string_values_jax.index(arg1))
        arg2_value = Bool('arg2_value')

        # Value assignments
        solver.add(arg1_value == list_of_string_values_jax.index(arg1))
        solver.add(arg2_value == arg2)

        # Constraints for rule 27
        rule_27(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_27(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value']}, neg)
