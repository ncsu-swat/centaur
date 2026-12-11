import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# every index below n is a valid non-negative Bernoulli index (Rule 14)

rule_14 = lambda s, v, n=False: (
    s.add(Not(And(v["arg1_value"] >= 1, (And([Implies(v_2 < (v["arg1_value"] - 1 + 1), And(v_2 >= 0, v_2 < v["arg1_value"])) for v_2 in range(6)])))) if n else
          And(v["arg1_value"] >= 1, (And([Implies(v_2 < (v["arg1_value"] - 1 + 1), And(v_2 >= 0, v_2 < v["arg1_value"])) for v_2 in range(6)]))))
)

def rule_14_func(arg1, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, (int, np.integer)) and not isinstance(arg1, bool)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_value = Int('arg1_value')

        # Value assignments
        solver.add(arg1_value == int(arg1))

        # Constraints for rule 14
        rule_14(solver, {'arg1_value': arg1_value})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_14(solver, {'arg1_value': arg1['value']}, neg)
