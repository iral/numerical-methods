import re
import math
import numpy as np
import sympy as sp
from src.solvers import preprocess_function

def parse_function_for_numpy(func_str):
    return preprocess_function(func_str)

def calculate_function_values(func_str, x_values):
    try:
        x_sym = sp.Symbol('x')
        processed = preprocess_function(func_str)
        processed = processed.replace('ln', 'log')
        f_expr = sp.sympify(processed)
        f_num = sp.lambdify(x_sym, f_expr, "numpy")
        
        y_values = []
        for x in x_values:
            try:
                val = float(f_num(x))
                if np.isnan(val) or np.isinf(val):
                    y_values.append(float('nan'))
                else:
                    y_values.append(val)
            except Exception as e:
                y_values.append(float('nan'))
        return y_values
    except Exception as e:
        print(f"Error calculating function: {e}")
        return None