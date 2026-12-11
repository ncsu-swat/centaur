import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# float angle must be larger than the pole at -π/2 or be at least 2 (Rule 103)

rule_103 = lambda s, v, n=False: (
    s.add(Not(Or(v["arg1_value"] > -1.5707963, v["arg1_value"] >= 2.0)) if n else
          Or(v["arg1_value"] > -1.5707963, v["arg1_value"] >= 2.0))
)

def rule_103_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not isinstance(arg1, (float, np.floating)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Real('arg1_value')

        # Value assignments
        solver.add(arg1_value == arg1)

        # Constraints for rule 103
        rule_103(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_103(solver, {'arg1_value': arg1['value']}, neg)
