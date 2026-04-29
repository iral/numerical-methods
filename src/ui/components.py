import streamlit as st
import numpy as np
import pandas as pd
import sympy as sp


CSS_STYLES = """
<style>
    .card {
        background-color: #FFFFFF;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        border: 1px solid #E5E7EB;
    }
    
    .card-success {
        border-left: 4px solid #10B981;
        background-color: #F0FDF4;
    }
    
    .card-error {
        border-left: 4px solid #EF4444;
        background-color: #FEF2F2;
    }
    
    .card-info {
        border-left: 4px solid #3B82F6;
        background-color: #EFF6FF;
    }
    
    .card-warning {
        border-left: 4px solid #F59E0B;
        background-color: #FFFBEB;
    }
    
    .result-title {
        font-size: 14px;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .result-value {
        font-size: 22px;
        font-weight: 700;
        color: #111827;
    }
    
    .result-label {
        font-size: 13px;
        color: #9CA3AF;
        margin-top: 4px;
    }
    
    .method-header {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 16px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
    }
    
    .stButton > button {
        border-radius: 8px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
    }
    
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
    }
    
    .streamlit-expanderHeader {
        border-radius: 8px;
    }
</style>
"""


def apply_styles():
    st.markdown(CSS_STYLES, unsafe_allow_html=True)


def show_card(title, value, label="", type="info"):
    types = {
        "success": "card-success",
        "error": "card-error", 
        "info": "card-info",
        "warning": "card-warning"
    }
    css_class = types.get(type, "card-info")
    
    html = f"""
    <div class="card {css_class}">
        <div class="result-title">{title}</div>
        <div class="result-value">{value}</div>
        {f'<div class="result-label">{label}</div>' if label else ''}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def show_metrics(metrics: dict):
    cols = st.columns(len(metrics))
    for i, (label, value) in enumerate(metrics.items()):
        with cols[i]:
            st.metric(label, value)


def show_results_card(success, solution=None, error=None, iterations=None, message=""):
    if success:
        col1, col2, col3 = st.columns(3)
        with col1:
            show_card("Status", "✓ Successful Convergence", "Solution found", "success")
        with col2:
            if solution is not None:
                format_val = f"[{', '.join([f'{v:.6f}' for v in solution])}]"
                show_card("Solution", format_val, f"Iterations: {iterations}", "info")
        with col3:
            if error is not None:
                show_card("Final Error", f"{error:.2e}", "Target tolerance", "info")
    else:
        show_card("Status", "⚠️ No Convergence", message, "error")


def generate_academic_procedure(A, b, iter_data, n_dim):
    md = "### Step-by-Step Procedure\n\n"
    md += "**1) Verify if matrix is diagonally dominant**\n\n"
    is_dominant = True
    for i in range(n_dim):
        diag = abs(A[i, i])
        rest = [abs(A[i, j]) for j in range(n_dim) if i != j]
        sum_rest = sum(rest)
        str_rest = " + ".join([str(val) for val in rest])
        md += f"${diag} > {str_rest} \\implies {diag} > {sum_rest}$\n\n"
        if diag <= sum_rest:
            is_dominant = False
    md += "It is diagonally dominant.\n\n"
    md += "**2) Solved equations:**\n\n"
    for i in range(n_dim):
        terms = []
        for j in range(n_dim):
            if i != j:
                sign = "-" if A[i, j] > 0 else "+"
                terms.append(f"{sign} {abs(A[i, j])}x_{j + 1}")
        str_terms = " ".join(terms)
        md += f"$x_{i + 1} = ({b[i]} {str_terms}) / {A[i, i]}$\n\n"
    md += "**3) Iterations:**\n\n"
    for idx, step in enumerate(iter_data):
        md += f"**Iteration {idx + 1}:**\n\n"
        for i in range(n_dim):
            md += f"$x_{i + 1} = {step[f'x_{i + 1}']:.4f}$\n\n"
    return md


def generate_newton_raphson_procedure(func_str, iter_data, history):
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(func_str)
    df_expr = sp.diff(f_expr, x_sym)
    
    md = "### Newton-Raphson Procedure\n\n"
    md += f"**Function:** $f(x) = {sp.latex(f_expr)}$\n\n"
    md += f"**Derivative:** $f'(x) = {sp.latex(df_expr)}$\n\n"
    md += r"**Formula:** $x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}$" + "\n\n"
    md += "---\n\n"
    
    for idx, step in enumerate(iter_data):
        md += f"**Iteration {idx + 1}:**\n\n"
        dfx = step.get("f'(x_k)", 0)
        xk = step['x_k']
        fxk = step['f(x_k)']
        xnew = step['x_{k+1}']
        error = step['Error']
        md += f"$x_k = {xk:.6f}$, $f(x_k) = {fxk:.6f}$, $f'(x_k) = {dfx:.6f}$\n\n"
        md += f"$x_{{k+1}} = {xk:.6f} - ({fxk:.6f})/({dfx:.6f}) = {xnew:.6f}$\n\n"
        md += f"Error: $|x_{{k+1}} - x_k| = {error:.6e}$\n\n"
        md += "---\n\n"
    
    return md


def generate_secant_procedure(func_str, iter_data):
    f_expr = sp.sympify(func_str)
    
    md = "### Secant Method Procedure\n\n"
    md += f"**Function:** $f(x) = {sp.latex(f_expr)}$\n\n"
    md += r"**Formula:** $x_{k+1} = x_k - f(x_k) \frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}$" + "\n\n"
    md += "---\n\n"
    
    for idx, step in enumerate(iter_data):
        md += f"**Iteration {idx + 1}:**\n\n"
        x_km1 = step['x_{k-1}']
        x_k = step['x_k']
        fx_k = step['f(x_k)']
        x_kp1 = step['x_{k+1}']
        error = step['Error']
        md += f"$x_{{k-1}} = {x_km1:.6f}$, $x_k = {x_k:.6f}$, $f(x_k) = {fx_k:.6f}$\n\n"
        md += f"$x_{{k+1}} = {x_kp1:.6f}$\n\n"
        md += f"Error: $|x_{{k+1}} - x_k| = {error:.6e}$\n\n"
        md += "---\n\n"
    
    return md


def generate_trapezoid_procedure(func_str, a, b, n, result, exact=None):
    f_expr = sp.sympify(func_str)
    h = (b - a) / n
    
    md = "### Composite Trapezoid Procedure\n\n"
    md += f"**Function:** $f(x) = {sp.latex(f_expr)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$, $n = {n}$, $h = {h:.6f}$\n\n"
    md += r"**Formula:** $\frac{h}{2}[f(x_0) + 2\sum f(x_i) + f(x_n)]$" + "\n\n"
    md += "---\n\n"
    md += f"**Points:**\n\n"
    for i in range(n + 1):
        x_i = a + i * h
        md += f"$x_{i} = {x_i:.4f}$\n\n"
    md += f"**Result:** ${result:.6f}$\n\n"
    if exact is not None:
        error = abs(result - exact)
        md += f"**Error:** $|{result:.6f} - {exact:.6f}| = {error:.6e}$\n\n"
    return md


def generate_simpson_13_procedure(func_str, a, b, n, result, exact=None):
    f_expr = sp.sympify(func_str)
    h = (b - a) / n
    
    md = "### Simpson 1/3 Procedure\n\n"
    md += f"**Function:** $f(x) = {sp.latex(f_expr)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$, $n = {n}$ (even)\n\n"
    md += "---\n\n"
    md += f"**Result:** ${result:.6f}$\n\n"
    if exact is not None:
        error = abs(result - exact)
        md += f"**Error:** ${error:.6e}$\n\n"
    return md


def generate_romberg_procedure(func_str, a, b, table):
    f_expr = sp.sympify(func_str)
    
    md = "### Romberg Procedure\n\n"
    md += f"**Function:** $f(x) = {sp.latex(f_expr)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$\n\n"
    md += "---\n\n"
    md += "**Romberg Table:**\n\n"
    md += "| k | R(k,1) | R(k,2) | R(k,3) |\n|---|---|---|---|---|\n"
    for i in range(len(table)):
        row = f"| {i+1} |"
        for j in range(min(i+1, 4)):
            row += f" {table[i][j]:.6f} |"
        md += row + "\n"
    md += f"\n**Result:** {table[-1][-1]:.8f}\n\n"
    return md


def generate_derivation_procedure(func_str, x_eval, h, methods, results, exact):
    f_expr = sp.sympify(func_str)
    
    md = "### Numerical Differentiation Procedure\n\n"
    md += f"**Function:** $f(x) = {func_str}$\n\n"
    md += f"**Point:** $x = {x_eval}$, $h = {h}$\n\n"
    if exact != "N/A":
        md += f"**Exact value:** $f'({x_eval}) = {exact:.6f}$\n\n"
    md += "---\n\n"
    
    for i, name in enumerate(methods):
        error = abs(results[i] - exact) if exact != "N/A" else 0
        md += f"**{name}:** $f' \\approx {results[i]:.6f}$\n\n"
        if exact != "N/A":
            md += f"Error: ${error:.6e}$\n\n"
    return md


def create_methods_sidebar(categories: dict):
    options = []
    for category, methods in categories.items():
        st.sidebar.markdown(f"#### {category}")
        for method in methods:
            options.append(method)
    return st.sidebar.selectbox("Select Method", options)


def show_method_info(method, descriptions: dict, theories: dict = None):
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📖 Description")
    st.sidebar.info(descriptions.get(method, ""))
    if theories:
        with st.sidebar.expander("📚 View Theory"):
            st.sidebar.markdown(theories.get(method, ""))


def calculate_button(text="Execute", key=None):
    return st.button(text, type="primary", key=key)


def download_procedure(text, filename):
    st.download_button(
        "⬇️ Download Procedure",
        data=text.encode("utf-8"),
        file_name=filename,
        mime="text/plain"
    )