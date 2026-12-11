import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# subscripts must not be a non-equation keyword, which would contain invalid characters (Rule 27)

rule_27 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(And(And(And(And(And(And(And(And(And(And(And(And(v["arg1_value"] != 5, v["arg1_value"] != 6), v["arg1_value"] != 7), v["arg1_value"] != 8), v["arg1_value"] != 9), v["arg1_value"] != 10), v["arg1_value"] != 11), v["arg1_value"] != 12), v["arg1_value"] != 13), v["arg1_value"] != 14), v["arg1_value"] != 15), v["arg1_value"] != 16), v["arg1_value"] != 19), v["arg1_value"] != 20), v["arg1_value"] != 38), v["arg1_value"] != 39), v["arg1_value"] != 37)) if n else
          And(And(And(And(And(And(And(And(And(And(And(And(And(And(And(And(v["arg1_value"] != 5, v["arg1_value"] != 6), v["arg1_value"] != 7), v["arg1_value"] != 8), v["arg1_value"] != 9), v["arg1_value"] != 10), v["arg1_value"] != 11), v["arg1_value"] != 12), v["arg1_value"] != 13), v["arg1_value"] != 14), v["arg1_value"] != 15), v["arg1_value"] != 16), v["arg1_value"] != 19), v["arg1_value"] != 20), v["arg1_value"] != 38), v["arg1_value"] != 39), v["arg1_value"] != 37))
)

def rule_27_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, str):
            return False

        # Variable declarations
        solver = Solver()
        solver.add(arg1_value == list_of_string_values_jax.index(arg1))

        # Value assignments
        solver.add(arg1_value == list_of_string_values_jax.index(arg1))

        # Constraints for rule 27
        rule_27(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_27(solver, {'arg1_value': arg1['value']}, neg)
