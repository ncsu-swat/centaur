import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# with promise_in_bounds, indices must lie inside operand along the first scattered dimension (Rule 24)

rule_24 = lambda s, v, n=False: (
    s.add(Not(If(v["arg4_value"] == 33, And(And(v["arg3_length"] > 0, Select(v["arg2_range"], 0) >= 0), Select(v["arg2_range"], 1) <= Select(v["arg1_shape"], Select(v["arg3_values"], 0)) - 1), True)) if n else
          If(v["arg4_value"] == 33, And(And(v["arg3_length"] > 0, Select(v["arg2_range"], 0) >= 0), Select(v["arg2_range"], 1) <= Select(v["arg1_shape"], Select(v["arg3_values"], 0)) - 1), True))
)

def rule_24_func(arg1, arg2, arg3, arg4, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))
    arg4 = next(iter(arg4.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not isinstance(arg2, np.ndarray):
            return False
        if not (isinstance(arg3, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg3)):
            return False
        if not isinstance(arg4, str):
            return False

        # Variable declarations
        solver = Solver()
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg2_range = Array('arg2_range', IntSort(), IntSort())
        arg3_length = Int('arg3_length')
        arg3_values = Array('arg3_values', IntSort(), IntSort())
        solver.add(arg4_value == list_of_string_values_jax.index(arg4))

        # Value assignments
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        arg2_range = Store(arg2_range, 0, int(np.min(arg2)))
        arg2_range = Store(arg2_range, 1, int(np.max(arg2)))
        solver.add(arg3_length == len(arg3))
        for i in range(len(arg3)):
            arg3_values = Store(arg3_values, i, arg3[i])
        solver.add(arg4_value == list_of_string_values_jax.index(arg4))

        # Constraints for rule 24
        rule_24(solver, {'arg1_shape': arg1_shape, 'arg2_range': arg2_range, 'arg3_length': arg3_length, 'arg3_values': arg3_values, 'arg4_value': arg4_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_24(solver, {'arg1_shape': arg1['shape'], 'arg2_range': arg2['range'], 'arg3_length': arg3['length'], 'arg3_values': arg3['values'], 'arg4_value': arg4['value']}, neg)
