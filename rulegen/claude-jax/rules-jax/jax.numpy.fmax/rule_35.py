import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# float scalar x1 must be finite-range, and tensor x2 must be non-scalar with a floating or complex dtype (Rule 35)

rule_35 = lambda s, v, n=False: (
    s.add(Not(And(And(And(And(v["arg1_value"] > -340282346638528859811704183484516925440, v["arg1_value"] < 340282346638528859811704183484516925440), v["arg2_ndim"] >= 1), v["arg2_dtype"] >= 6), v["arg2_dtype"] <= 10)) if n else
          And(And(And(And(v["arg1_value"] > -340282346638528859811704183484516925440, v["arg1_value"] < 340282346638528859811704183484516925440), v["arg2_ndim"] >= 1), v["arg2_dtype"] >= 6), v["arg2_dtype"] <= 10))
)

def rule_35_func(arg1, arg2, solver=None, neg=False):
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
        arg2_ndim = Int('arg2_ndim')
        arg2_dtype = Int('arg2_dtype')

        # Value assignments
        solver.add(arg1_value == arg1)
        solver.add(arg2_ndim == arg2.ndim)
        solver.add(arg2_dtype == list_of_available_dtypes.index(arg2.dtype))

        # Constraints for rule 35
        rule_35(solver, {'arg1_value': arg1_value, 'arg2_dtype': arg2_dtype, 'arg2_ndim': arg2_ndim})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_35(solver, {'arg1_value': arg1['value'], 'arg2_dtype': arg2['dtype'], 'arg2_ndim': arg2['ndim']}, neg)
