import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# scalar union: q is positive and x exceeds 1, with x not smaller than q when q is below 1 (Rule 21)

rule_21 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg2_value"] > 0, v["arg1_value"] > 1), (If(v["arg2_value"] < 1, v["arg1_value"] >= v["arg2_value"], True)))) if n else
          And(And(v["arg2_value"] > 0, v["arg1_value"] > 1), (If(v["arg2_value"] < 1, v["arg1_value"] >= v["arg2_value"], True))))
)

def rule_21_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, (float, np.floating))):
            return False
        if not ((isinstance(arg2, (int, np.integer)) and not isinstance(arg2, bool)) or isinstance(arg2, (float, np.floating))):
            return False

        # Variable declarations
        solver = Solver()

        # Value assignments

        # Constraints for rule 21
        rule_21(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_21(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value']}, neg)
