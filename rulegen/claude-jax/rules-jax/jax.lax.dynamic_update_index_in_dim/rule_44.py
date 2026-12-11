import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# boolean operand can only receive a float update of 0 or 1, with a valid scalar tensor index (Rule 44)

rule_44 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(v["arg3_ndim"] == 0, v["arg4_value"] >= 0), v["arg4_value"] < v["arg1_ndim"]), Select(v["arg3_range"], 1) < Select(v["arg1_shape"], v["arg4_value"])), (If(v["arg1_dtype"] == 0, Or(v["arg2_value"] == 0, v["arg2_value"] == 1), True)))) if n else
          And(And(And(And(v["arg3_ndim"] == 0, v["arg4_value"] >= 0), v["arg4_value"] < v["arg1_ndim"]), Select(v["arg3_range"], 1) < Select(v["arg1_shape"], v["arg4_value"])), (If(v["arg1_dtype"] == 0, Or(v["arg2_value"] == 0, v["arg2_value"] == 1), True))))
)

def rule_44_func(arg1, arg2, arg3, arg4, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))
    arg4 = next(iter(arg4.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not isinstance(arg2, (float, np.floating)):
            return False
        if not isinstance(arg3, np.ndarray):
            return False
        if not (isinstance(arg4, (int, np.integer)) and not isinstance(arg4, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg1_dtype = Int('arg1_dtype')
        arg2_value = Real('arg2_value')
        arg3_ndim = Int('arg3_ndim')
        arg3_range = Array('arg3_range', IntSort(), IntSort())
        arg4_value = Int('arg4_value')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg1_dtype == list_of_available_dtypes.index(arg1.dtype))
        solver.add(arg2_value == arg2)
        solver.add(arg3_ndim == arg3.ndim)
        arg3_range = Store(arg3_range, 0, int(np.min(arg3)))
        arg3_range = Store(arg3_range, 1, int(np.max(arg3)))
        solver.add(arg4_value == int(arg4))

        # Constraints for rule 44
        rule_44(solver, {'arg1_shape': arg1_shape, 'arg1_dtype': arg1_dtype, 'arg1_ndim': arg1_ndim, 'arg2_value': arg2_value, 'arg3_range': arg3_range, 'arg3_ndim': arg3_ndim, 'arg4_value': arg4_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_44(solver, {'arg1_shape': arg1['shape'], 'arg1_dtype': arg1['dtype'], 'arg1_ndim': arg1['ndim'], 'arg2_value': arg2['value'], 'arg3_range': arg3['range'], 'arg3_ndim': arg3['ndim'], 'arg4_value': arg4['value']}, neg)
