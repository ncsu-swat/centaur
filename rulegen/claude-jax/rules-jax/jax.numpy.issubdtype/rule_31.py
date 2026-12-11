import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a dtype-or-string arg1 must not be a layout or padding keyword (Rule 31)

rule_31 = lambda s, v, n=False: (
    s.add(Not(And(And(v["arg1_value"] != 19, v["arg1_value"] != 20), v["arg1_value"] != 16)) if n else
          And(And(v["arg1_value"] != 19, v["arg1_value"] != 20), v["arg1_value"] != 16))
)

def rule_31_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, torch.dtype) or isinstance(arg1, tf.dtypes.DType) or isinstance(arg1, np.dtype)) or isinstance(arg1, str)):
            return False

        # Variable declarations
        solver = Solver()

        # Value assignments

        # Constraints for rule 31
        rule_31(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_31(solver, {'arg1_value': arg1['value']}, neg)
