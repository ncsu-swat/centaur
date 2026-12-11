import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# nan, posinf and neginf tensors are mutually broadcast-compatible with x, so their ranks are bounded by the rank of x (Rule 4)

rule_4 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(And(v["arg2_ndim"] <= v["arg1_ndim"], v["arg3_ndim"] <= v["arg1_ndim"]), v["arg4_ndim"] <= v["arg1_ndim"]), (And([Implies(v_6 < (v["arg2_ndim"] - 1 + 1), (Or(Select(v["arg2_shape"], v_6) == 1, Select(v["arg2_shape"], v_6) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg2_ndim"] + v_6)))) for v_6 in range(6)]))), (And([Implies(v_7 < (v["arg3_ndim"] - 1 + 1), (Or(Select(v["arg3_shape"], v_7) == 1, Select(v["arg3_shape"], v_7) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg3_ndim"] + v_7)))) for v_7 in range(6)]))), (And([Implies(v_8 < (v["arg4_ndim"] - 1 + 1), (Or(Select(v["arg4_shape"], v_8) == 1, Select(v["arg4_shape"], v_8) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg4_ndim"] + v_8)))) for v_8 in range(6)])))) if n else
          And(And(And(And(And(v["arg2_ndim"] <= v["arg1_ndim"], v["arg3_ndim"] <= v["arg1_ndim"]), v["arg4_ndim"] <= v["arg1_ndim"]), (And([Implies(v_6 < (v["arg2_ndim"] - 1 + 1), (Or(Select(v["arg2_shape"], v_6) == 1, Select(v["arg2_shape"], v_6) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg2_ndim"] + v_6)))) for v_6 in range(6)]))), (And([Implies(v_7 < (v["arg3_ndim"] - 1 + 1), (Or(Select(v["arg3_shape"], v_7) == 1, Select(v["arg3_shape"], v_7) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg3_ndim"] + v_7)))) for v_7 in range(6)]))), (And([Implies(v_8 < (v["arg4_ndim"] - 1 + 1), (Or(Select(v["arg4_shape"], v_8) == 1, Select(v["arg4_shape"], v_8) == Select(v["arg1_shape"], v["arg1_ndim"] - v["arg4_ndim"] + v_8)))) for v_8 in range(6)]))))
)

def rule_4_func(arg1, arg2, arg3, arg4, solver=None, neg=False):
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
        if not isinstance(arg3, np.ndarray):
            return False
        if not isinstance(arg4, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg1_shape = Array('arg1_shape', IntSort(), IntSort())
        arg2_ndim = Int('arg2_ndim')
        arg2_shape = Array('arg2_shape', IntSort(), IntSort())
        arg3_ndim = Int('arg3_ndim')
        arg3_shape = Array('arg3_shape', IntSort(), IntSort())
        arg4_ndim = Int('arg4_ndim')
        arg4_shape = Array('arg4_shape', IntSort(), IntSort())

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
        solver.add(arg4_ndim == arg4.ndim)
        for i in range(arg4.ndim):
            arg4_shape = Store(arg4_shape, i, arg4.shape[i])

        # Constraints for rule 4
        rule_4(solver, {'arg1_shape': arg1_shape, 'arg1_ndim': arg1_ndim, 'arg2_shape': arg2_shape, 'arg2_ndim': arg2_ndim, 'arg3_shape': arg3_shape, 'arg3_ndim': arg3_ndim, 'arg4_shape': arg4_shape, 'arg4_ndim': arg4_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_4(solver, {'arg1_shape': arg1['shape'], 'arg1_ndim': arg1['ndim'], 'arg2_shape': arg2['shape'], 'arg2_ndim': arg2['ndim'], 'arg3_shape': arg3['shape'], 'arg3_ndim': arg3['ndim'], 'arg4_shape': arg4['shape'], 'arg4_ndim': arg4['ndim']}, neg)
