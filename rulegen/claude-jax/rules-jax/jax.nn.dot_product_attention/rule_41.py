import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# key_value_seq_lengths values must be non-negative and not exceed the key length S (Rule 41)

rule_41 = lambda s, v, n=False: (
    s.add(Not(And(Select(v["arg1_range"], 0) >= 0, (If(v["arg2_ndim"] == 4, Select(v["arg1_range"], 1) <= Select(v["arg2_shape"], 1), Select(v["arg1_range"], 1) <= Select(v["arg2_shape"], 0))))) if n else
          And(Select(v["arg1_range"], 0) >= 0, (If(v["arg2_ndim"] == 4, Select(v["arg1_range"], 1) <= Select(v["arg2_shape"], 1), Select(v["arg1_range"], 1) <= Select(v["arg2_shape"], 0)))))
)

def rule_41_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not isinstance(arg2, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_range = Array('arg1_range', IntSort(), IntSort())
        arg2_ndim = Int('arg2_ndim')
        arg2_shape = Array('arg2_shape', IntSort(), IntSort())

        # Value assignments
        arg1_range = Store(arg1_range, 0, int(np.min(arg1)))
        arg1_range = Store(arg1_range, 1, int(np.max(arg1)))
        solver.add(arg2_ndim == arg2.ndim)
        for i in range(arg2.ndim):
            arg2_shape = Store(arg2_shape, i, arg2.shape[i])

        # Constraints for rule 41
        rule_41(solver, {'arg1_range': arg1_range, 'arg2_shape': arg2_shape, 'arg2_ndim': arg2_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_41(solver, {'arg1_range': arg1['range'], 'arg2_shape': arg2['shape'], 'arg2_ndim': arg2['ndim']}, neg)
