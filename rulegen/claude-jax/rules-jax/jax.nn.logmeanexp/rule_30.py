import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# tuple axis entries must be valid and pairwise distinct (Rule 30)

rule_30 = lambda s, v, n=False: (
    s.add(Not(And((And([Implies(v_3 < (v["arg2_length"] - 1 + 1), (And(Select(v["arg2_values"], v_3) >= 0 - v["arg1_ndim"], Select(v["arg2_values"], v_3) < v["arg1_ndim"]))) for v_3 in range(6)])), (And([Implies(v_4 < (v["arg2_length"] - 1 + 1), And([Implies(v_5 < (v["arg2_length"] - 1 + 1), (If(v_4 != v_5, Select(v["arg2_values"], v_4) != Select(v["arg2_values"], v_5), True))) for v_5 in range(6)])) for v_4 in range(6)])))) if n else
          And((And([Implies(v_3 < (v["arg2_length"] - 1 + 1), (And(Select(v["arg2_values"], v_3) >= 0 - v["arg1_ndim"], Select(v["arg2_values"], v_3) < v["arg1_ndim"]))) for v_3 in range(6)])), (And([Implies(v_4 < (v["arg2_length"] - 1 + 1), And([Implies(v_5 < (v["arg2_length"] - 1 + 1), (If(v_4 != v_5, Select(v["arg2_values"], v_4) != Select(v["arg2_values"], v_5), True))) for v_5 in range(6)])) for v_4 in range(6)]))))
)

def rule_30_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, np.ndarray):
            return False
        if not (isinstance(arg2, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg2)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_ndim = Int('arg1_ndim')
        arg2_length = Int('arg2_length')
        arg2_values = Array('arg2_values', IntSort(), IntSort())

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        solver.add(arg2_length == len(arg2))
        for i in range(len(arg2)):
            arg2_values = Store(arg2_values, i, arg2[i])

        # Constraints for rule 30
        rule_30(solver, {'arg1_ndim': arg1_ndim, 'arg2_length': arg2_length, 'arg2_values': arg2_values})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_30(solver, {'arg1_ndim': arg1['ndim'], 'arg2_length': arg2['length'], 'arg2_values': arg2['values']}, neg)
