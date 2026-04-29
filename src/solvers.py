import numpy as np
import sympy as sp
import re
import math
from .config import AppConfig as Cfg


def preprocess_function(func_str):
    func = func_str.strip()
    
    replacements = [
        (r'\be\^([a-zA-Z])', r'exp(\1)'),
        (r'\be\^(\()', r'exp\1'),
        (r'\be\^', 'exp'),
        (r'\be(\d)', r'E\1'),
        (r'\bsin\b', 'sin'),
        (r'\bcos\b', 'cos'),
        (r'\btan\b', 'tan'),
        (r'\bln\b', 'ln'),
        (r'\blog10\b', 'log10'),
        (r'\blog\b', 'log10'),
        (r'\bsqrt\b', 'sqrt'),
        (r'\babs\b', 'Abs'),
    ]
    
    for pattern, repl in replacements:
        func = re.sub(pattern, repl, func, flags=re.IGNORECASE)
    
    func = func.replace('^', '**')
    
    return func


def format_function_latex(func_str):
    func = func_str.strip()
    
    replacements = [
        ('e^x', r'e^{x}'),
        ('e^', r'e^'),
        ('sin', r'\sin'),
        ('cos', r'\cos'),
        ('tan', r'\tan'),
        ('ln', r'\ln'),
        ('log', r'\log'),
        ('sqrt', r'\sqrt'),
        ('exp', r'e^'),
    ]
    
    for old, new in replacements:
        func = func.replace(old, new)
    
    func = func.replace('**', '^')
    func = func.replace('*', '')
    
    return func


class NumericalSolvers:
    @staticmethod
    def forward_difference_2points(f, x, h):
        return (f(x + h) - f(x)) / h

    @staticmethod
    def backward_difference_2points(f, x, h):
        return (f(x) - f(x - h)) / h

    @staticmethod
    def three_point_central(f, x, h):
        return (f(x + h) - f(x - h)) / (2 * h)

    @staticmethod
    def five_point_central(f, x, h):
        return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)

    @staticmethod
    def second_derivative_central(f, x, h):
        return (f(x - h) - 2 * f(x) + f(x + h)) / (h ** 2)

    @staticmethod
    def third_derivative_central(f, x, h):
        return (f(x - 2 * h) - 2 * f(x - h) + 2 * f(x + h) - f(x + 2 * h)) / (2 * h ** 3)

    @staticmethod
    def fourth_derivative_central(f, x, h):
        return (f(x - 2 * h) - 4 * f(x - h) + 6 * f(x) - 4 * f(x + h) + f(x + 2 * h)) / (h ** 4)

    @staticmethod
    def richardson_extrapolation(f, x, h, method, order):
        f1 = method(f, x, h)
        f2 = method(f, x, h / 2)
        if order == 2:
            return (4 * f2 - f1) / 3
        return f2

    @staticmethod
    def newton_divided_difference(f, x_vals, y_vals, n):
        table = np.zeros((n, n))
        table[:, 0] = y_vals[:n]
        for j in range(1, n):
            for i in range(n - j):
                table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (x_vals[i + j] - x_vals[i])
        return table[0, :]

    @staticmethod
    def secant_method(func_str: str, x0: float, x1: float, tol: float, max_iter: int) -> dict:
        x_sym = sp.Symbol("x")
        try:
            processed = preprocess_function(func_str)
            f_expr = sp.sympify(processed)
        except Exception:
            return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: Cfg.ERR_FUNC_PARSE}
        f_num = sp.lambdify(x_sym, f_expr, "numpy")

        x_prev, x_curr = float(x0), float(x1)
        x_history, errors, iter_data = [x_curr], [], []

        for k in range(max_iter):
            try:
                fx_prev = float(f_num(x_prev))
                fx_curr = float(f_num(x_curr))
            except Exception:
                return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: Cfg.ERR_FUNC_PARSE}

            if fx_curr - fx_prev == 0:
                return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: "Division by zero in secant method"}

            x_new = x_curr - fx_curr * (x_curr - x_prev) / (fx_curr - fx_prev)
            error = abs(x_new - x_curr)

            x_history.append(x_new)
            errors.append(error)

            iter_data.append({
                "Iteration": k + 1,
                "x_{k-1}": x_prev,
                "x_k": x_curr,
                "x_{k+1}": x_new,
                "f(x_k)": fx_curr,
                "Error": error,
            })

            if error < tol:
                return {
                    Cfg.RES_SUCCESS: True,
                    Cfg.RES_HISTORY: x_history,
                    Cfg.RES_ERRORS: errors,
                    Cfg.RES_F_EVAL: f_num,
                    Cfg.RES_ITER_DATA: iter_data,
                    Cfg.RES_MSG: Cfg.MSG_SUCCESS,
                }

            x_prev, x_curr = x_curr, x_new

        return {
            Cfg.RES_SUCCESS: False,
            Cfg.RES_HISTORY: x_history,
            Cfg.RES_ERRORS: errors,
            Cfg.RES_F_EVAL: f_num,
            Cfg.RES_ITER_DATA: iter_data,
            Cfg.RES_MSG: Cfg.ERR_NO_CONV,
        }

    @staticmethod
    def newton_divided_differences(x_data, y_data):
        n = len(x_data)
        table = np.zeros((n, n))
        table[:, 0] = y_data
        for j in range(1, n):
            for i in range(n - j):
                table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (x_data[i + j] - x_data[i])
        return table[0, :]

    @staticmethod
    def newton_raphson_multivariable(funcs_str: list, x0: np.ndarray, tol: float, max_iter: int) -> dict:
        n = len(funcs_str)
        x_sym = sp.symbols('x0:' + str(n))
        
        try:
            f_exprs = [sp.sympify(f) for f in funcs_str]
            J = sp.Matrix([[sp.diff(f, x_sym[i]) for i in range(n)] for f in f_exprs])
        except Exception:
            return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: "Error parsing functions or calculating Jacobian"}
        
        f_num = sp.lambdify(x_sym, f_exprs, "numpy")
        J_num = sp.lambdify(x_sym, J, "numpy")
        
        x_val = x0.astype(float)
        errors, iter_data = [], []
        
        for k in range(max_iter):
            try:
                F = np.array(f_num(*x_val))
                J_inv = np.linalg.inv(J_num(*x_val))
                delta = -J_inv @ F
                x_new = x_val + delta
            except Exception as e:
                return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: f"Error in iteration: {str(e)}"}
            
            error = float(np.linalg.norm(delta, ord=np.inf))
            errors.append(error)
            
            step = {"Iteration": k + 1, "Error": error}
            for i in range(n):
                step[f"x_{i}"] = x_new[i]
            iter_data.append(step)
            
            if error < tol:
                return {
                    Cfg.RES_SUCCESS: True,
                    Cfg.RES_SOL: x_new,
                    Cfg.RES_ERRORS: errors,
                    Cfg.RES_ITER_DATA: iter_data,
                    Cfg.RES_MSG: Cfg.MSG_SUCCESS,
                }
            
            x_val = x_new
        
        return {
            Cfg.RES_SUCCESS: False,
            Cfg.RES_SOL: x_val,
            Cfg.RES_ERRORS: errors,
            Cfg.RES_ITER_DATA: iter_data,
            Cfg.RES_MSG: Cfg.ERR_NO_CONV,
        }

    @staticmethod
    def composite_trapezoid(f, a, b, n):
        h = (b - a) / n
        result = 0.5 * (f(a) + f(b))
        for i in range(1, n):
            result += f(a + i * h)
        return result * h

    @staticmethod
    def simpson_1_3(f, a, b, n):
        if n % 2 != 0:
            n += 1
        h = (b - a) / n
        result = f(a) + f(b)
        for i in range(1, n):
            if i % 2 == 0:
                result += 2 * f(a + i * h)
            else:
                result += 4 * f(a + i * h)
        return result * h / 3

    @staticmethod
    def simpson_3_8(f, a, b, n):
        if n % 3 != 0:
            n = ((n // 3) + 1) * 3
        h = (b - a) / n
        result = f(a) + f(b)
        for i in range(1, n):
            if i % 3 == 0:
                result += 2 * f(a + i * h)
            else:
                result += 3 * f(a + i * h)
        return result * 3 * h / 8

    @staticmethod
    def romberg(f, a, b, level):
        R = np.zeros((level, level))
        for i in range(level):
            n = 2 ** i
            R[i, 0] = NumericalSolvers.composite_trapezoid(f, a, b, n)

        for j in range(1, level):
            for i in range(j, level):
                R[i, j] = (4 ** j * R[i, j - 1] - R[i - 1, j - 1]) / (4 ** j - 1)

        iter_data = []
        for i in range(level):
            for j in range(i + 1):
                iter_data.append({
                    "Level": i + 1,
                    "Order": j + 1,
                    "Value": R[i, j]
                })

        return {
            "result": R[level - 1, level - 1],
            "table": R,
            "iter_data": iter_data,
        }

    @staticmethod
    def gauss_seidel(
        A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float, max_iter: int
    ) -> dict:
        n = len(b)
        x = x0.copy()
        errors, iter_data = [], []

        for k in range(max_iter):
            x_old = x.copy()
            for i in range(n):
                s1 = np.dot(A[i, :i], x[:i])
                s2 = np.dot(A[i, i + 1 :], x_old[i + 1 :])
                x[i] = (b[i] - s1 - s2) / A[i, i]

            error = float(np.linalg.norm(x - x_old, ord=np.inf))
            errors.append(error)

            step = {"Iteration": k + 1, "Absolute Error": error}
            for idx, val in enumerate(x):
                step[f"x_{idx + 1}"] = val
            iter_data.append(step)

            if error < tol:
                return {
                    Cfg.RES_SUCCESS: True,
                    Cfg.RES_SOL: x,
                    Cfg.RES_ERRORS: errors,
                    Cfg.RES_ITER_DATA: iter_data,
                    Cfg.RES_MSG: Cfg.MSG_SUCCESS,
                }

        return {
            Cfg.RES_SUCCESS: False,
            Cfg.RES_SOL: x,
            Cfg.RES_ERRORS: errors,
            Cfg.RES_ITER_DATA: iter_data,
            Cfg.RES_MSG: Cfg.ERR_NO_CONV,
        }

    @staticmethod
    def richardson(
        A: np.ndarray,
        b: np.ndarray,
        x0: np.ndarray,
        omega: float,
        tol: float,
        max_iter: int,
    ) -> dict:
        x = x0.copy()
        errors, iter_data = [], []

        for k in range(max_iter):
            x_old = x.copy()
            x = x + omega * (b - np.dot(A, x))

            error = float(np.linalg.norm(x - x_old, ord=np.inf))
            errors.append(error)

            step = {"Iteration": k + 1, "Absolute Error": error}
            for idx, val in enumerate(x):
                step[f"x_{idx + 1}"] = val
            iter_data.append(step)

            if error < tol:
                return {
                    Cfg.RES_SUCCESS: True,
                    Cfg.RES_SOL: x,
                    Cfg.RES_ERRORS: errors,
                    Cfg.RES_ITER_DATA: iter_data,
                    Cfg.RES_MSG: Cfg.MSG_SUCCESS,
                }

        return {
            Cfg.RES_SUCCESS: False,
            Cfg.RES_SOL: x,
            Cfg.RES_ERRORS: errors,
            Cfg.RES_ITER_DATA: iter_data,
            Cfg.RES_MSG: Cfg.ERR_NO_CONV,
        }

    @staticmethod
    def newton_raphson(func_str: str, x0: float, tol: float, max_iter: int) -> dict:
        x_sym = sp.Symbol("x")
        try:
            processed = preprocess_function(func_str)
            f_expr = sp.sympify(processed)
            df_expr = sp.diff(f_expr, x_sym)
        except Exception:
            return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: Cfg.ERR_FUNC_PARSE}

        f_num = sp.lambdify(x_sym, f_expr, "numpy")
        df_num = sp.lambdify(x_sym, df_expr, "numpy")

        x_val = float(x0)
        x_history, errors, iter_data = [x_val], [], []

        for k in range(max_iter):
            try:
                fx = float(f_num(x_val))
                dfx = float(df_num(x_val))
            except Exception:
                return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: Cfg.ERR_FUNC_PARSE}

            if dfx == 0:
                return {Cfg.RES_SUCCESS: False, Cfg.RES_MSG: Cfg.ERR_ZERO_DERIV}

            x_new = x_val - fx / dfx
            error = abs(x_new - x_val)

            x_history.append(x_new)
            errors.append(error)

            iter_data.append(
                {
                    "Iteration": k + 1,
                    "x_k": x_val,
                    "f(x_k)": fx,
                    "f'(x_k)": dfx,
                    "x_{k+1}": x_new,
                    "Error": error,
                }
            )

            if error < tol:
                return {
                    Cfg.RES_SUCCESS: True,
                    Cfg.RES_HISTORY: x_history,
                    Cfg.RES_ERRORS: errors,
                    Cfg.RES_F_EVAL: f_num,
                    Cfg.RES_ITER_DATA: iter_data,
                    Cfg.RES_MSG: Cfg.MSG_SUCCESS,
                }
            x_val = x_new

        return {
            Cfg.RES_SUCCESS: False,
            Cfg.RES_HISTORY: x_history,
            Cfg.RES_ERRORS: errors,
            Cfg.RES_F_EVAL: f_num,
            Cfg.RES_ITER_DATA: iter_data,
            Cfg.RES_MSG: Cfg.ERR_NO_CONV,
        }