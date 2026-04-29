import streamlit as st
import traceback
import functools
import numpy as np


class ErrorHandler:
    @staticmethod
    def show_error(title, message, details=None):
        st.error(f"**{title}**\n\n{message}")
        if details:
            with st.expander("ℹ️ Technical Details"):
                st.code(details, language="python")

    @staticmethod
    def show_warning(title, message):
        st.warning(f"**{title}**\n\n{message}")

    @staticmethod
    def show_info(title, message):
        st.info(f"**{title}**\n\n{message}")

    @staticmethod
    def validate_matrix(A, b):
        if A.shape[0] != A.shape[1]:
            return False, "Matrix must be square"
        if A.shape[0] != len(b):
            return False, f"Incompatible dimensions: matrix {A.shape[0]}x{A.shape[0]}, vector {len(b)}"
        if np.any(np.diag(A) == 0):
            return False, "Zero elements on diagonal"
        return True, None

    @staticmethod
    def validate_function(func_str):
        import sympy as sp
        try:
            sp.sympify(func_str)
            return True, None
        except Exception as e:
            return False, f"Invalid function: {str(e)}"

    @staticmethod
    def validate_interval(a, b):
        if a >= b:
            return False, "Lower bound must be less than upper bound"
        return True, None

    @staticmethod
    def validate_subintervals(n, method):
        if method == "Simpson 1/3" and n % 2 != 0:
            return False, "Simpson 1/3 requires even number of subintervals"
        if method == "Simpson 3/8" and n % 3 != 0:
            return False, "Simpson 3/8 requires multiples of 3 subintervals"
        return True, None


def handle_errors(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except np.linalg.LinAlgError as e:
            ErrorHandler.show_error(
                "Linear Algebra Error",
                "Matrix is singular or cannot be inverted",
                str(e)
            )
            return None
        except ZeroDivisionError:
            ErrorHandler.show_error(
                "Division by Zero",
                "Denominator is zero at some step in calculation",
                traceback.format_exc()
            )
            return None
        except ValueError as e:
            ErrorHandler.show_error(
                "Invalid Value",
                str(e),
                traceback.format_exc()
            )
            return None
        except Exception as e:
            ErrorHandler.show_error(
                "Unexpected Error",
                "An unexpected error occurred",
                traceback.format_exc()
            )
            return None
    return wrapper


def safe_execute(func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        return result, None
    except Exception as e:
        return None, str(e)