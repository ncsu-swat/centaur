import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# tensor index value is within the operand's extent along the axis, depending on allow_negative_indices (Rule 21)

rule_21 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg2_value"] >= 0, v["arg2_value"] < v["arg1_ndim"]), Select(v["arg3_range"], 1) < Select(v["arg1_shape"], v["arg2_value"])), (If(v["arg4_value"] == True, Select(v["arg3_range"], 0) >= -1 * Select(v["arg1_shape"], v["arg2_value"]), Select(v["arg3_range"], 0) >= 0)))) if n else
          And(And(And(v["arg2_value"] >= 0, v["arg2_value"] < v["arg1_ndim"]), Select(v["arg3_range"], 1) < Select(v["arg1_shape"], v["arg2_value"])), (If(v["arg4_value"] == True, Select(v["arg3_range"], 0) >= -1 * Select(v["arg1_shape"], v["arg2_value"]), Select(v["arg3_range"], 0) >= 0))))
)

def rule_21_func(arg1, arg2, arg3, arg4, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))
    arg4 = next(iter(arg4.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not (isinstance(arg2, (int, np.integer)) and not isinstance(arg2, bool)):
            return False
        if not isinstance(arg3, np.ndarray):
            return False
        if not isinstance(arg4, bool):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg2_value = Int('arg2_value')
        arg3_range = Array('arg3_range', IntSort(), IntSort())
        arg4_value = Bool('arg4_value')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg2_value == int(arg2))
        arg3_range = Store(arg3_range, 0, int(np.min(arg3)))
        arg3_range = Store(arg3_range, 1, int(np.max(arg3)))
        solver.add(arg4_value == arg4)

        # Constraints for rule 21
        rule_21(solver, {'arg1_shape': arg1_shape, 'arg1_ndim': arg1_ndim, 'arg2_value': arg2_value, 'arg3_range': arg3_range, 'arg4_value': arg4_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_21(solver, {'arg1_shape': arg1['shape'], 'arg1_ndim': arg1['ndim'], 'arg2_value': arg2['value'], 'arg3_range': arg3['range'], 'arg4_value': arg4['value']}, neg)
