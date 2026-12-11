import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# every axis value in the closed range [v_2, v_2] must lie within the rank bounds, so the axis is a valid index of a 3D tensor; suppresses "axis 3 is out of bounds for array of dimension 3" (Rule 39)

rule_39 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_ndim"] == 3, (And([Implies(i < (v["arg2_value"] + 1), And(i > -4, i < 3)) for i in range(6)])))) if n else
          And(v["arg1_ndim"] == 3, (And([Implies(i < (v["arg2_value"] + 1), And(i > -4, i < 3)) for i in range(6)]))))
)

def rule_39_func(arg1, arg2, solver=None, neg=False):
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
        arg2_value = Int('arg2_value')

        # Value assignments
        solver.add(arg1_ndim == arg1.ndim)
        solver.add(arg2_value == int(arg2))

        # Constraints for rule 39
        rule_39(solver, {'arg1_ndim': arg1_ndim, 'arg2_value': arg2_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_39(solver, {'arg1_ndim': arg1['ndim'], 'arg2_value': arg2['value']}, neg)
