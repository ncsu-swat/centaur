import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# output dtype must be a signed integer or floating-point type to represent products (Rule 4)

rule_4 = lambda s, v, n=False: (
    s.add(Not(Or((And(v["arg1_value"] >= 1, v["arg1_value"] <= 4)), (And(v["arg1_value"] >= 6, v["arg1_value"] <= 8)))) if n else
          Or((And(v["arg1_value"] >= 1, v["arg1_value"] <= 4)), (And(v["arg1_value"] >= 6, v["arg1_value"] <= 8))))
)

def rule_4_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, torch.dtype) or isinstance(arg1, tf.dtypes.DType) or isinstance(arg1, np.dtype)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')

        # Value assignments
        solver.add(arg1_value == list_of_available_dtypes.index(np_dtype(arg1)))

        # Constraints for rule 4
        rule_4(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_4(solver, {'arg1_value': arg1['value']}, neg)
