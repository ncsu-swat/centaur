import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a list shape with a dtype that is a string name or a numeric code from 6 to 10 (Rule 50)

rule_50 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_length"] >= 1, (Or(Or(v["arg2_value"] == 38, v["arg2_value"] == 39), (And(v["arg2_value"] >= 6, v["arg2_value"] <= 10)))))) if n else
          And(v["arg1_length"] >= 1, (Or(Or(v["arg2_value"] == 38, v["arg2_value"] == 39), (And(v["arg2_value"] >= 6, v["arg2_value"] <= 10))))))
)

def rule_50_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, list) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg1)):
            return False
        if not ((isinstance(arg2, torch.dtype) or isinstance(arg2, tf.dtypes.DType) or isinstance(arg2, np.dtype)) or isinstance(arg2, str)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_length = Int('arg1_length')

        # Value assignments
        solver.add(arg1_length == len(arg1))

        # Constraints for rule 50
        rule_50(solver, {'arg1_length': arg1_length, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_50(solver, {'arg1_length': arg1['length'], 'arg2_value': arg2['value']}, neg)
