import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# loc values are bounded relative to x, avoiding overflow in exp(-(x - loc (Rule 10)

rule_10 = lambda s, v, n=False: (
    s.add(Not(Or((Or([And(i < (v["arg3_ndim"] - 1 + 1), Select(v["arg3_shape"], i) == 0) for i in range(6)])), (And(Select(v["arg3_range"], 0) > 0, Select(v["arg2_range"], 1) <= Select(v["arg1_range"], 1) + 1000 * Select(v["arg3_range"], 0))))) if n else
          Or((Or([And(i < (v["arg3_ndim"] - 1 + 1), Select(v["arg3_shape"], i) == 0) for i in range(6)])), (And(Select(v["arg3_range"], 0) > 0, Select(v["arg2_range"], 1) <= Select(v["arg1_range"], 1) + 1000 * Select(v["arg3_range"], 0)))))
)

def rule_10_func(arg1, arg2, arg3, solver=None, neg=False):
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
        arg2_range = Array('arg2_range', IntSort(), IntSort())
        arg3_ndim = Int('arg3_ndim')
        arg3_shape = Array('arg3_shape', IntSort(), IntSort())
        arg3_range = Array('arg3_range', IntSort(), IntSort())

        # Value assignments
        arg1_range = Store(arg1_range, 0, int(np.min(arg1)))
        arg1_range = Store(arg1_range, 1, int(np.max(arg1)))
        arg2_range = Store(arg2_range, 0, int(np.min(arg2)))
        arg2_range = Store(arg2_range, 1, int(np.max(arg2)))
        solver.add(arg3_ndim == arg3.ndim)
        for i in range(arg3.ndim):
            arg3_shape = Store(arg3_shape, i, arg3.shape[i])
        arg3_range = Store(arg3_range, 0, int(np.min(arg3)))
        arg3_range = Store(arg3_range, 1, int(np.max(arg3)))

        # Constraints for rule 10
        rule_10(solver, {'arg1_range': arg1_range, 'arg2_range': arg2_range, 'arg3_shape': arg3_shape, 'arg3_range': arg3_range, 'arg3_ndim': arg3_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_10(solver, {'arg1_range': arg1['range'], 'arg2_range': arg2['range'], 'arg3_shape': arg3['shape'], 'arg3_range': arg3['range'], 'arg3_ndim': arg3['ndim']}, neg)
