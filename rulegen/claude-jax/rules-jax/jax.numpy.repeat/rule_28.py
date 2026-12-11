import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# a positive repeats tensor maximum requires a positive total_repeat_length, and repeats is 1D and non-negative (Rule 28)

rule_28 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg1_ndim"] == 1, Select(v["arg1_range"], 0) >= 0), v["arg2_value"] >= 0), (If(Select(v["arg1_range"], 1) > 0, v["arg2_value"] > 0, True)))) if n else
          And(And(And(v["arg1_ndim"] == 1, Select(v["arg1_range"], 0) >= 0), v["arg2_value"] >= 0), (If(Select(v["arg1_range"], 1) > 0, v["arg2_value"] > 0, True))))
)

def rule_28_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not (isinstance(arg2, (int, np.integer)) and not isinstance(arg2, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_range = Array('arg1_range', IntSort(), IntSort())
        arg2_value = Int('arg2_value')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        arg1_range = Store(arg1_range, 0, int(np.min(arg1)))
        arg1_range = Store(arg1_range, 1, int(np.max(arg1)))
        solver.add(arg2_value == int(arg2))

        # Constraints for rule 28
        rule_28(solver, {'arg1_range': arg1_range, 'arg1_ndim': arg1_ndim, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_28(solver, {'arg1_range': arg1['range'], 'arg1_ndim': arg1['ndim'], 'arg2_value': arg2['value']}, neg)
