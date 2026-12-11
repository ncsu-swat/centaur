import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# scalar float x has bounded magnitude and beta tensor has a bounded positive range, so |x|^beta stays finite (Rule 44)

rule_44 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg1_value"] >= -100, v["arg1_value"] <= 100), Select(v["arg2_range"], 0) > 0), Select(v["arg2_range"], 1) <= 10)) if n else
          And(And(And(v["arg1_value"] >= -100, v["arg1_value"] <= 100), Select(v["arg2_range"], 0) > 0), Select(v["arg2_range"], 1) <= 10))
)

def rule_44_func(arg1, arg2, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False
        if not isinstance(arg2, np.ndarray):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')
        arg2_range = Array('arg2_range', IntSort(), IntSort())

        # Value assignments
        solver.add(arg1_value == arg1)
        arg2_range = Store(arg2_range, 0, int(np.min(arg2)))
        arg2_range = Store(arg2_range, 1, int(np.max(arg2)))

        # Constraints for rule 44
        rule_44(solver, {'arg1_value': arg1_value, 'arg2_range': arg2_range})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_44(solver, {'arg1_value': arg1['value'], 'arg2_range': arg2['range']}, neg)
