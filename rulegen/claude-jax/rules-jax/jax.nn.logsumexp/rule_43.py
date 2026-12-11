import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# b and a boolean where must both be broadcastable to a (Rule 43)

rule_43 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(v["arg3_dtype"] == 0, v["arg2_ndim"] <= v["arg1_ndim"]), v["arg3_ndim"] <= v["arg1_ndim"]), (And([Implies(i < (v["arg2_ndim"] + 1), Or(Select(v["arg2_shape"], v["arg2_ndim"] - i) == 1, Select(v["arg2_shape"], v["arg2_ndim"] - i) == Select(v["arg1_shape"], v["arg1_ndim"] - i))) for i in range(6)]))), (And([Implies(j < (v["arg3_ndim"] + 1), Or(Select(v["arg3_shape"], v["arg3_ndim"] - j) == 1, Select(v["arg3_shape"], v["arg3_ndim"] - j) == Select(v["arg1_shape"], v["arg1_ndim"] - j))) for j in range(6)])))) if n else
          And(And(And(And(v["arg3_dtype"] == 0, v["arg2_ndim"] <= v["arg1_ndim"]), v["arg3_ndim"] <= v["arg1_ndim"]), (And([Implies(i < (v["arg2_ndim"] + 1), Or(Select(v["arg2_shape"], v["arg2_ndim"] - i) == 1, Select(v["arg2_shape"], v["arg2_ndim"] - i) == Select(v["arg1_shape"], v["arg1_ndim"] - i))) for i in range(6)]))), (And([Implies(j < (v["arg3_ndim"] + 1), Or(Select(v["arg3_shape"], v["arg3_ndim"] - j) == 1, Select(v["arg3_shape"], v["arg3_ndim"] - j) == Select(v["arg1_shape"], v["arg1_ndim"] - j))) for j in range(6)]))))
)

def rule_43_func(arg1, arg2, arg3, solver=None, neg=False):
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
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg2_ndim = Int('arg2_ndim')
        arg2_shape = Array('arg2_shape', IntSort(), IntSort())
        arg3_ndim = Int('arg3_ndim')
        arg3_shape = Array('arg3_shape', IntSort(), IntSort())
        arg3_dtype = Int('arg3_dtype')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        for i in range(arg1.ndim):
            arg1_shape = Store(arg1_shape, i, arg1.shape[i])
        solver.add(arg2_ndim == arg2.ndim)
        for i in range(arg2.ndim):
            arg2_shape = Store(arg2_shape, i, arg2.shape[i])
        solver.add(arg3_ndim == arg3.ndim)
        for i in range(arg3.ndim):
            arg3_shape = Store(arg3_shape, i, arg3.shape[i])
        solver.add(arg3_dtype == list_of_available_dtypes.index(arg3.dtype))

        # Constraints for rule 43
        rule_43(solver, {'arg1_shape': arg1_shape, 'arg1_ndim': arg1_ndim, 'arg2_shape': arg2_shape, 'arg2_ndim': arg2_ndim, 'arg3_ndim': arg3_ndim, 'arg3_shape': arg3_shape, 'arg3_dtype': arg3_dtype})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_43(solver, {'arg1_shape': arg1['shape'], 'arg1_ndim': arg1['ndim'], 'arg2_shape': arg2['shape'], 'arg2_ndim': arg2['ndim'], 'arg3_ndim': arg3['ndim'], 'arg3_shape': arg3['shape'], 'arg3_dtype': arg3['dtype']}, neg)
