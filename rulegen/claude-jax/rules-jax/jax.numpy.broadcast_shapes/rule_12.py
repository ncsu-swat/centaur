import numpy as np
import torch 
import tensorflow as tf
import jax
import jax.numpy as jnp

from utils.defaults import MAX_N_DIM, MAX_SZ_DIM, MAX_SZ_NUM, list_of_available_dtypes, list_of_string_values_jax, np_dtype
from z3 import *

# last dimensions of three non-empty tuple shapes must be mutually broadcast-compatible (Rule 12)

rule_12 = lambda s, v, n=False: (
    s.add(Not(If(And(And(v["arg1_length"] > 0, v["arg2_length"] > 0), v["arg3_length"] > 0), And(And((Or(Or(Select(v["arg1_values"], v["arg1_length"] - 1) == Select(v["arg2_values"], v["arg2_length"] - 1), Select(v["arg1_values"], v["arg1_length"] - 1) == 1), Select(v["arg2_values"], v["arg2_length"] - 1) == 1)), (Or(Or(Select(v["arg1_values"], v["arg1_length"] - 1) == Select(v["arg3_values"], v["arg3_length"] - 1), Select(v["arg1_values"], v["arg1_length"] - 1) == 1), Select(v["arg3_values"], v["arg3_length"] - 1) == 1))), (Or(Or(Select(v["arg2_values"], v["arg2_length"] - 1) == Select(v["arg3_values"], v["arg3_length"] - 1), Select(v["arg2_values"], v["arg2_length"] - 1) == 1), Select(v["arg3_values"], v["arg3_length"] - 1) == 1))), True)) if n else
          If(And(And(v["arg1_length"] > 0, v["arg2_length"] > 0), v["arg3_length"] > 0), And(And((Or(Or(Select(v["arg1_values"], v["arg1_length"] - 1) == Select(v["arg2_values"], v["arg2_length"] - 1), Select(v["arg1_values"], v["arg1_length"] - 1) == 1), Select(v["arg2_values"], v["arg2_length"] - 1) == 1)), (Or(Or(Select(v["arg1_values"], v["arg1_length"] - 1) == Select(v["arg3_values"], v["arg3_length"] - 1), Select(v["arg1_values"], v["arg1_length"] - 1) == 1), Select(v["arg3_values"], v["arg3_length"] - 1) == 1))), (Or(Or(Select(v["arg2_values"], v["arg2_length"] - 1) == Select(v["arg3_values"], v["arg3_length"] - 1), Select(v["arg2_values"], v["arg2_length"] - 1) == 1), Select(v["arg3_values"], v["arg3_length"] - 1) == 1))), True))
)

def rule_12_func(arg1, arg2, arg3, solver=None, neg=False):
    arg1 = next(iter(arg1.values()))
    arg2 = next(iter(arg2.values()))
    arg3 = next(iter(arg3.values()))

    # Invariant learning phase
    if not solver:
        if not (isinstance(arg1, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg1)):
            return False
        if not (isinstance(arg2, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg2)):
            return False
        if not (isinstance(arg3, tuple) and all((isinstance(e, (int, np.integer)) and not isinstance(e, bool)) for e in arg3)):
            return False

        # Variable declarations
        solver = Solver()
        arg1_length = Int('arg1_length')
        arg1_values = Array('arg1_values', IntSort(), IntSort())
        arg2_length = Int('arg2_length')
        arg2_values = Array('arg2_values', IntSort(), IntSort())
        arg3_length = Int('arg3_length')
        arg3_values = Array('arg3_values', IntSort(), IntSort())

        # Value assignments
        solver.add(arg1_length == len(arg1))
        for i in range(len(arg1)):
            arg1_values = Store(arg1_values, i, arg1[i])
        solver.add(arg2_length == len(arg2))
        for i in range(len(arg2)):
            arg2_values = Store(arg2_values, i, arg2[i])
        solver.add(arg3_length == len(arg3))
        for i in range(len(arg3)):
            arg3_values = Store(arg3_values, i, arg3[i])

        # Constraints for rule 12
        rule_12(solver, {'arg1_length': arg1_length, 'arg1_values': arg1_values, 'arg2_length': arg2_length, 'arg2_values': arg2_values, 'arg3_length': arg3_length, 'arg3_values': arg3_values})
        return solver.check() == sat

    # Fuzz input generation phase
    else:
        rule_12(solver, {'arg1_length': arg1['length'], 'arg1_values': arg1['values'], 'arg2_length': arg2['length'], 'arg2_values': arg2['values'], 'arg3_length': arg3['length'], 'arg3_values': arg3['values']}, neg)
