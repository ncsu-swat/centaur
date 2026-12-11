import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# dtype input is an unsigned or float dtype index: uint8, float16, float32, float64 (Rule 88)

rule_88 = lambda s, v, n=False: (
    s.add(Not(Or(v["arg1_value"] == 5, (And(v["arg1_value"] >= 6, v["arg1_value"] <= 8)))) if n else
          Or(v["arg1_value"] == 5, (And(v["arg1_value"] >= 6, v["arg1_value"] <= 8))))
)

def rule_88_func(arg1, solver=None, neg=False):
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

        # Constraints for rule 88
        rule_88(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_88(solver, {'arg1_value': arg1['value']}, neg)
