import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# index_dtype is a signed integer dtype other than int8: 2–4 (Rule 43)

rule_43 = lambda s, v, n=False: (
    s.add(Not(And(And(And(v["arg1_value"] != 0, v["arg1_value"] != 1), v["arg1_value"] != 5), v["arg1_value"] < 6)) if n else
          And(And(And(v["arg1_value"] != 0, v["arg1_value"] != 1), v["arg1_value"] != 5), v["arg1_value"] < 6))
)

def rule_43_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, torch.dtype) or isinstance(arg1, tf.dtypes.DType) or isinstance(arg1, np.dtype)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')

        # Value assignments
        solver.add(arg1_value == list_of_available_dtypes.index(np_dtype(arg1)))

        # Constraints for rule 43
        rule_43(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_43(solver, {'arg1_value': arg1['value']}, neg)
