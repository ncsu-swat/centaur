import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a scalar int or float operand combined with a 64-bit or larger target dtype is disallowed, and the value must be nonnegative when the target is unsigned uint8 (Rule 21)

rule_21 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg2_value"] != 4, v["arg2_value"] != 8), v["arg2_value"] != 10), (If(v["arg2_value"] == 5, v["arg1_value"] >= 0, True)))) if n else
          And(And(And(v["arg2_value"] != 4, v["arg2_value"] != 8), v["arg2_value"] != 10), (If(v["arg2_value"] == 5, v["arg1_value"] >= 0, True))))
)

def rule_21_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not ((isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)) or isinstance(arg1, (float, np.floating))):
            return False
        if not (isinstance(arg2, torch.dtype) or isinstance(arg2, tf.dtypes.DType) or isinstance(arg2, np.dtype)):
            return False

        # Variable declarations
        solver = Solver()
        arg2_value = Int('arg2_value')

        # Value assignments
        solver.add(arg2_value == list_of_available_dtypes.index(np_dtype(arg2)))

        # Constraints for rule 21
        rule_21(solver, {'arg1_value': arg1_value, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_21(solver, {'arg1_value': arg1['value'], 'arg2_value': arg2['value']}, neg)
