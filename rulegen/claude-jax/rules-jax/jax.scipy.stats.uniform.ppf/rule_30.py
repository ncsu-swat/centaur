import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# q is a valid probability tensor, scale is positive and bounded, and loc's dtype matches the floating dtype of scale (Rule 30)

rule_30 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(And(And(Select(v["arg1_range"], 0) >= 0, Select(v["arg1_range"], 1) <= 1), Select(v["arg3_range"], 0) > 0), Select(v["arg3_range"], 1) <= 1000), v["arg2_dtype"] == v["arg3_dtype"]), v["arg3_dtype"] >= 6), v["arg3_dtype"] <= 8)) if n else
          And(And(And(And(And(And(Select(v["arg1_range"], 0) >= 0, Select(v["arg1_range"], 1) <= 1), Select(v["arg3_range"], 0) > 0), Select(v["arg3_range"], 1) <= 1000), v["arg2_dtype"] == v["arg3_dtype"]), v["arg3_dtype"] >= 6), v["arg3_dtype"] <= 8))
)

def rule_30_func(arg1, arg2, arg3, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not isinstance(arg2, np.ndarray):
            return False
        if not isinstance(arg3, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_range = Array('arg1_range', IntSort(), IntSort())
        arg2_dtype = Int('arg2_dtype')
        arg3_dtype = Int('arg3_dtype')
        arg3_range = Array('arg3_range', IntSort(), IntSort())

        # Value assignments
        arg1_range = Store(arg1_range, 0, int(np.min(arg1)))
        arg1_range = Store(arg1_range, 1, int(np.max(arg1)))
        solver.add(arg2_dtype == list_of_available_dtypes.index(arg2.dtype))
        solver.add(arg3_dtype == list_of_available_dtypes.index(arg3.dtype))
        arg3_range = Store(arg3_range, 0, int(np.min(arg3)))
        arg3_range = Store(arg3_range, 1, int(np.max(arg3)))

        # Constraints for rule 30
        rule_30(solver, {'arg1_range': arg1_range, 'arg2_dtype': arg2_dtype, 'arg3_range': arg3_range, 'arg3_dtype': arg3_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_30(solver, {'arg1_range': arg1['range'], 'arg2_dtype': arg2['dtype'], 'arg3_range': arg3['range'], 'arg3_dtype': arg3['dtype']}, neg)
