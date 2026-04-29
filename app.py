import streamlit as st
import numpy as np
import pandas as pd
import sympy as sp
from src import AppConfig as Cfg, Validators, NumericalSolvers, Plotter, preprocess_function
from src.ui import components as ui
from src.function_parser import calculate_function_values

st.set_page_config(
    page_title=Cfg.PAGE_TITLE, page_icon=Cfg.PAGE_ICON, layout=Cfg.LAYOUT
)
ui.apply_styles()
st.title(Cfg.MAIN_TITLE)


def display_card(title, value, label="", type="info"):
    ui.show_card(title, value, label, type)


def display_metrics(metrics: dict):
    cols = st.columns(len(metrics))
    for i, (label, value) in enumerate(metrics.items()):
        with cols[i]:
            st.metric(label, value)


@st.cache_data
def generate_complex_system(n):
    if n == 3:
        A = np.array([[5.0, -1.0, 1.0], [-1.0, 6.0, -2.0], [1.0, -2.0, 7.0]])
        b = np.array([[5.0], [3.0], [6.0]])
    else:
        np.random.seed(42 + n)
        A = np.random.uniform(-2, 2, (n, n))
        np.fill_diagonal(A, np.sum(np.abs(A), axis=1) + np.random.uniform(0.5, 2.0, n))
        A = (A + A.T) / 2
        b = np.random.uniform(-5, 5, (n, 1))
    return pd.DataFrame(A), pd.DataFrame(b, columns=["b"])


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

    if is_dominant:
        md += "It is strictly diagonally dominant matrix, which guarantees convergence.\n\n"
    else:
        md += "The matrix is not strictly dominant.\n\n"

    md += "**2) Write the solved equations**\n\n"
    for i in range(n_dim):
        terms = []
        for j in range(n_dim):
            if i != j:
                sign = "-" if A[i, j] > 0 else "+"
                terms.append(f"{sign} {abs(A[i, j])}x_{j + 1}")
        str_terms = " ".join(terms)
        md += f"$x_{i + 1} = ({b[i]} {str_terms}) / {A[i, i]}$\n\n"

    md += "**3) Show initial value**\n\n"
    md += "$X^{(0)}$ all variables take the value of zero.\n\n"

    md += "**4) Write the iterations with class format**\n\n"
    for idx, step in enumerate(iter_data):
        md += f"**X ({idx + 1})**\n\n"
        for i in range(n_dim):
            md += f"$x_{i + 1} = {step[f'x_{i + 1}']:.4f}$\n\n"

        md += "*Note: in each iteration we calculate x1 with previous x2 and x3. Then x2 is calculated with new x1. Then x3 is calculated with new x1 and x2.*\n\n"
        md += "---\n\n"

    return md


def generate_newton_raphson_procedure(func_str, iter_data, history):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    df_expr = sp.diff(f_expr, x_sym)
    
    md = "### Newton-Raphson Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += f"**Derivative:** $f'(x) = {sp.latex(df_expr)}$\n\n"
    md += "**Formula:** $x_{k+1} = x_k - \\frac{f(x_k)}{f'(x_k)}$" + "\n\n"
    md += "---\n\n"
    
    for idx, step in enumerate(iter_data):
        md += f"**Iteration {idx + 1}**\n\n"
        dfx = step.get("f'(x_k)", 0)
        xk = step['x_k']
        fxk = step['f(x_k)']
        xnew = step['x_{k+1}']
        error = step['Error']
        md += f"Data: $x_k = {xk:.6f}$, $f(x_k) = {fxk:.6f}$, $f'(x_k) = {dfx:.6f}$\n\n"
        md += f"Calculation: $x_{{k+1}} = {xk:.6f} - ({fxk:.6f})/({dfx:.6f}) = {xnew:.6f}$\n\n"
        md += f"Error: $|x_{{k+1}} - x_k| = {error:.6e}$\n\n"
        md += "---\n\n"
    
    return md


def generate_secant_procedure(func_str, iter_data):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    
    md = "### Secant Method Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += r"**Formula:** $x_{k+1} = x_k - f(x_k) \frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}$" + "\n\n"
    md += "---\n\n"
    
    for idx, step in enumerate(iter_data):
        md += f"**Iteration {idx + 1}**\n\n"
        x_km1 = step['x_{k-1}']
        x_k = step['x_k']
        fx_k = step['f(x_k)']
        x_kp1 = step['x_{k+1}']
        error = step['Error']
        md += f"Data: $x_{{k-1}} = {x_km1:.6f}$, $x_k = {x_k:.6f}$, $f(x_k) = {fx_k:.6f}$\n\n"
        md += f"Result: $x_{{k+1}} = {x_kp1:.6f}$\n\n"
        md += f"Error: $|x_{{k+1}} - x_k| = {error:.6e}$\n\n"
        md += "---\n\n"
    
    return md


def generate_trapezoid_procedure(func_str, a, b, n, result, exact=None):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    h = (b - a) / n
    
    md = "### Composite Trapezoid Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$\n\n"
    md += f"**Number of subintervals:** $n = {n}$\n\n"
    md += f"**Step:** $h = \\frac{{b-a}}{{n}} = \\frac{{{b}-{a}}}{{{n}}} = {h:.6f}$" + "\n\n"
    md += r"**Formula:** $\int_a^b f(x)dx \approx \frac{h}{2}[f(x_0) + 2\sum_{{i=1}}^{{n-1}} f(x_i) + f(x_n)]$" + "\n\n"
    md += "---\n\n"
    
    md += f"**Points:**\n\n"
    for i in range(n + 1):
        x_i = a + i * h
        md += f"$x_{i} = {a} + {i}({h:.4f}) = {x_i:.4f}$\n\n"
    
    md += "**Result:** $" + rf"\int_a^b f(x)dx \approx {result:.6f}" + "$" + "\n\n"
    
    if exact is not None:
        error = abs(result - exact)
        md += "**Exact integral:** $" + rf"\int_a^b f(x)dx = {exact:.6f}" + "$" + "\n\n"
        md += "**Error:** $" + rf"|{result:.6f} - {exact:.6f}| = {error:.6e}" + "$" + "\n\n"
    
    return md


def generate_simpson_13_procedure(func_str, a, b, n, result, exact=None):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    h = (b - a) / n
    
    md = "### Simpson 1/3 Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$\n\n"
    md += f"**Number of subintervals:** $n = {n}$ (must be even)\n\n"
    md += f"**Step:** $h = \\frac{{{b}-{a}}}{{{n}}} = {h:.6f}$" + "\n\n"
    md += r"**Formula:** $\int_a^b f(x)dx \approx \frac{h}{3}[f(x_0) + 4f(x_1) + 2f(x_2) + ... + 4f(x_{{n-1}}) + f(x_n)]$" + "\n\n"
    md += "---\n\n"
    
    md += f"**Pairs of subintervals (each pair uses Simpson formula):**\n\n"
    for i in range(0, n, 2):
        x0 = a + i * h
        x1 = a + (i+1) * h
        x2 = a + (i+2) * h
        md += f"Pair {i//2 + 1}: [$x_{i}$={x0:.4f}, $x_{i+1}$={x1:.4f}, $x_{i+2}$={x2:.4f}$]$\n\n"
    
    md += "**Result:** $" + rf"\int_a^b f(x)dx \approx {result:.6f}" + "$" + "\n\n"
    
    if exact is not None:
        error = abs(result - exact)
        md += "**Exact integral:** $" + rf"\int_a^b f(x)dx = {exact:.6f}" + "$" + "\n\n"
        md += "**Error:** $" + rf"|{result:.6f} - {exact:.6f}| = {error:.6e}" + "$" + "\n\n"
    
    return md


def generate_romberg_procedure(func_str, a, b, table):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    
    md = "### Romberg Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += f"**Interval:** $[{a}, {b}]$\n\n"
    md += "**Method:** Richardson extrapolation on trapezoid method\n\n"
    md += r"**Formula:** $R_{k+1,j} = \frac{4^j R_{k+1,j-1} - R_{k,j-1}}{4^j - 1}$" + "\n\n"
    md += "---\n\n"
    
    md += "**Romberg Table:**\n\n"
    md += "| k | R(k,1) | R(k,2) | R(k,3) | ... |\n"
    md += "|---|--------|--------|--------|-----|\n"
    
    for i in range(len(table)):
        row = f"| {i+1} |"
        for j in range(len(table[i])):
            if i >= j:
                row += f" {table[i][j]:.6f} |"
        md += row + "\n"
    
    md += f"\n**Final result (R[{len(table)-1},{len(table)-1}]):** {table[-1][-1]:.8f}\n\n"
    
    return md


def generate_derivation_procedure(func_str, x_eval, h, methods, results, exact):
    from src.solvers import format_function_latex
    x_sym = sp.Symbol("x")
    f_expr = sp.sympify(preprocess_function(func_str))
    
    md = "### Numerical Differentiation Step-by-Step Procedure\n\n"
    md += f"**Function:** $f(x) = {format_function_latex(func_str)}$\n\n"
    md += f"**Evaluation point:** $x = {x_eval}$\n\n"
    md += f"**Step:** $h = {h}$\n\n"
    if exact != "N/A":
        md += f"**Exact derivative value:** $f'({x_eval}) = {exact:.6f}$\n\n"
    md += "---\n\n"
    
    formulas = {
        "Forward (2 points)": r"$f'(x) = \frac{f(x+h) - f(x)}{h}$",
        "Backward (2 points)": r"$f'(x) = \frac{f(x) - f(x-h)}{h}$",
        "Central (3 points)": r"$f'(x) = \frac{f(x+h) - f(x-h)}{2h}$",
        "Central (5 points)": r"$f'(x) = \frac{f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)}{12h}$",
        "Second Derivative": r"$f''(x) = \frac{f(x-h) - 2f(x) + f(x+h)}{h^2}$",
        "Third Derivative": r"$f'''(x) = \frac{f(x-2h) - 2f(x-h) + 2f(x+h) - f(x+2h)}{2h^3}$",
        "Fourth Derivative": r"$f^{(4)}(x) = \frac{f(x-2h) - 4f(x-h) + 6f(x) - 4f(x+h) + f(x+2h)}{h^4}$"
    }
    
    for i, name in enumerate(methods):
        error = abs(results[i] - exact) if exact != "N/A" else 0
        md += f"**{name}**\n\n"
        formula = formulas.get(name, "")
        md += f"Formula: {formula}\n\n"
        md += f"Result: $f'({x_eval}) \\approx {results[i]:.6f}$\n\n"
        if exact != "N/A":
            md += f"Error: $|{results[i]:.6f} - {exact:.6f}| = {error:.6e}$\n\n"
        md += "---\n\n"
    
    return md


st.sidebar.markdown("### 📁 Categories")
category = st.sidebar.selectbox(
    "Select a category",
    list(Cfg.METHOD_CATEGORIES.keys()),
    format_func=lambda x: x
)

methods_category = Cfg.METHOD_CATEGORIES[category]
method = st.sidebar.selectbox(
    Cfg.SIDEBAR_TITLE,
    methods_category,
    format_func=lambda x: x.split(" ", 1)[-1] if " " in x else x
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📖 Description")
st.sidebar.info(Cfg.METHOD_DESCRIPTIONS.get(method, ""))

st.sidebar.markdown("---")
tol = st.sidebar.number_input(Cfg.LBL_TOL, value=Cfg.DEF_TOL, format="%.6f")
max_iter = st.sidebar.number_input(Cfg.LBL_MAX_ITER, value=Cfg.DEF_MAX_ITER, step=1)

if method in [Cfg.METHOD_GS, Cfg.METHOD_RICH]:
    st.header(f"{method} Method")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))

    n_dim = st.sidebar.number_input(
        Cfg.LBL_DIM, min_value=2, max_value=10, value=3, step=1
    )

    col1, col2 = st.columns([2, 1])
    base_A, base_b = generate_complex_system(n_dim)

    with col1:
        st.subheader(f"Matrix A ({n_dim}x{n_dim})")
        df_A = st.data_editor(base_A, width="stretch", hide_index=True)
    with col2:
        st.subheader(f"Vector b ({n_dim}x1)")
        df_b = st.data_editor(base_b, width="stretch", hide_index=True)

    A = df_A.to_numpy(dtype=float)
    b = df_b.to_numpy(dtype=float).flatten()
    x0 = np.zeros(n_dim)

    omega = Cfg.DEF_OMEGA
    if method == Cfg.METHOD_RICH:
        st.sidebar.markdown("### Relaxation Parameter")
        try:
            eigenvalues = np.linalg.eigvals(A)
            if np.all(np.isreal(eigenvalues)) and np.all(eigenvalues > 0):
                l_max, l_min = np.max(eigenvalues), np.min(eigenvalues)
                omega_opt = 2.0 / (l_max + l_min)
                st.sidebar.info(
                    r"💡 **Pro Tip:** For this matrix, the theoretical optimal $\omega$ is approx: **{omega_opt:.4f}**"
                )
            else:
                st.sidebar.warning(
                    "Matrix is not positive definite. Convergence is uncertain."
                )
        except:
            pass
        omega = st.sidebar.number_input(Cfg.LBL_OMEGA, value=0.15, step=0.01)

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Solution", type="primary"):
            if not Validators.is_square_and_matching(A, b):
                st.error(Cfg.ERR_DIM)
            elif Validators.has_zero_on_diagonal(A):
                st.error(Cfg.ERR_ZERO_DIAG)
            else:
                res = (
                    NumericalSolvers.gauss_seidel(A, b, x0, tol, max_iter)
                    if method == Cfg.METHOD_GS
                    else NumericalSolvers.richardson(A, b, x0, omega, tol, max_iter)
                )
                st.session_state["matrix_data"] = {
                    "res": res,
                    "A": A.copy(),
                    "b": b.copy(),
                    "n_dim": n_dim,
                    "method": method,
                }

    if (
        "matrix_data" in st.session_state
        and st.session_state["matrix_data"]["method"] == method
    ):
        data = st.session_state["matrix_data"]
        res, A_saved, b_saved, n_saved = (
            data["res"],
            data["A"],
            data["b"],
            data["n_dim"],
        )

        rho = (
            Validators.check_spectral_radius_gs(A_saved)
            if method == Cfg.METHOD_GS
            else Validators.check_spectral_radius_richardson(A_saved, omega)
        )
        if rho >= 1.0:
            st.error(f"{Cfg.WARN_SPECTRAL} (ρ = {rho:.4f})")
        else:
            st.info(
                f"🔬 Mathematical Diagnosis: Spectral Radius ρ(T) = {rho:.4f}. The system will converge."
            )

        if res[Cfg.RES_SUCCESS]:
            nice_format = "[" + ", ".join([f"{val:.6f}" for val in res[Cfg.RES_SOL]]) + "]"
            st.markdown("### 🎯 Results")
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Status", "✓ Successful Convergence", "Solution found", "success")
            with col2:
                display_card("Solution", nice_format, f"Dimension: {n_saved}", "info")
            with col3:
                final_error = res[Cfg.RES_ERRORS][-1] if res[Cfg.RES_ERRORS] else 0
                display_card("Final Error", f"{final_error:.2e}", "Target tolerance", "info")
        else:
            display_card("Status", "✗ No Convergence", "Check parameters", "error")

        if res.get(Cfg.RES_ITER_DATA):
            df_res = pd.DataFrame(res[Cfg.RES_ITER_DATA])
            tab1, tab2, tab3, tab4 = st.tabs(
                [
                    "📋 Log",
                    "📉 Convergence",
                    "🌌 3D",
                    "📝 Homework Mode",
                ]
            )

            with tab1:
                st.dataframe(df_res, width="stretch")
                st.download_button(
                    "⬇️ Export to CSV",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name="newton_raphson.csv",
                    mime="text/csv",
                    key="nr_csv_1",
                )

            with tab2:
                st.plotly_chart(
                    Plotter.plot_error(res[Cfg.RES_ERRORS], tol),
                    width="stretch",
                    key="gs_error_chart",
                )
            with tab3:
                if n_saved == 3 and res[Cfg.RES_SUCCESS]:
                    st.plotly_chart(
                        Plotter.plot_3d_planes(A_saved, b_saved, res[Cfg.RES_SOL]),
                        width="stretch",
                        key="gs_3d_chart",
                    )
                else:
                    st.info(
                        "3D spatial intersection is only available for 3x3 systems that converge."
                    )
            with tab4:
                if method == Cfg.METHOD_GS:
                    academic_text = generate_academic_procedure(
                        A_saved, b_saved, res[Cfg.RES_ITER_DATA], n_saved
                    )
                    st.markdown(academic_text)
                    st.download_button(
                        "⬇️ Download Procedure (.txt)",
                        data=academic_text.encode("utf-8"),
                        file_name="class_procedure.txt",
                        mime="text/plain",
                        key="download_procedure_gs",
                    )
                else:
                    st.info(
                        "Detailed academic breakdown is specifically configured for Gauss-Seidel."
                    )

elif method == Cfg.METHOD_NR:
    st.header(f"{method} Method")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
        if method in Cfg.METHOD_ERRORS:
            st.markdown("### ⚠️ Common Errors")
            for err in Cfg.METHOD_ERRORS[method]:
                st.markdown(f"- {err}")
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_FUNC)
    x0_input = st.number_input(Cfg.LBL_X0, value=Cfg.DEF_X0)

    if st.button("Find Root", type="primary"):
        res = NumericalSolvers.newton_raphson(func_input, x0_input, tol, max_iter)
        st.session_state["nr_data"] = {"res": res, "method": method}

    if (
        "nr_data" in st.session_state
        and st.session_state["nr_data"]["method"] == method
    ):
        res = st.session_state["nr_data"]["res"]

        st.markdown("### 🎯 Results")
        if res.get(Cfg.RES_SUCCESS):
            root = res[Cfg.RES_HISTORY][-1]
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Status", "✓ Root Found", f"Iterations: {len(res[Cfg.RES_HISTORY])}", "success")
            with col2:
                display_card("Root", f"x = {root:.8f}", "x value", "info")
            with col3:
                error = res[Cfg.RES_ERRORS][-1] if res[Cfg.RES_ERRORS] else 0
                display_card("Error", f"{error:.2e}", "Target tolerance reached", "info")
        elif not res.get(Cfg.RES_HISTORY):
            display_card("Status", "✗ Error", res[Cfg.RES_MSG], "error")
        else:
            display_card("Status", "⚠️ No Convergence", res[Cfg.RES_MSG], "warning")

        if res.get(Cfg.RES_ITER_DATA):
            df_res = pd.DataFrame(res[Cfg.RES_ITER_DATA])

            tab1, tab2, tab3, tab4 = st.tabs(
                [
                    "📋 Step-by-Step Log",
                    "📉 Error Convergence",
                    "🎬 Tangent Animation",
                    "📝 Homework Mode",
                ]
            )

            with tab1:
                st.dataframe(df_res, width="stretch")
                st.download_button(
                    "⬇️ Export to CSV",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name="newton_raphson.csv",
                    mime="text/csv",
                )

            with tab2:
                st.plotly_chart(
                    Plotter.plot_error(res[Cfg.RES_ERRORS], tol),
                    width="stretch",
                    key="nr_error_chart",
                )

            with tab3:
                st.markdown("### Iteration Browser")
                current_step = st.slider(
                    "Slide to see tangent line at each step",
                    min_value=1,
                    max_value=len(df_res),
                    value=1,
                    key="nr_slider_iterations",
                )
                step_dict = df_res.iloc[current_step - 1].to_dict()
                st.plotly_chart(
                    Plotter.plot_nr_step(
                        res[Cfg.RES_HISTORY], res[Cfg.RES_F_EVAL], step_dict
                    ),
                    width="stretch",
                )
            
            with tab4:
                academic_text = generate_newton_raphson_procedure(
                    func_input, res[Cfg.RES_ITER_DATA], res[Cfg.RES_HISTORY]
                )
                st.markdown(academic_text)
                st.download_button(
                    "⬇️ Download Procedure (.txt)",
                    data=academic_text.encode("utf-8"),
                    file_name="newton_raphson_procedure.txt",
                    mime="text/plain",
                    key="download_nr_procedure",
                )

elif method == Cfg.METHOD_SECANT:
    st.header(f"{method} Method")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
        if method in Cfg.METHOD_ERRORS:
            st.markdown("### ⚠️ Common Errors")
            for err in Cfg.METHOD_ERRORS[method]:
                st.markdown(f"- {err}")
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_FUNC)
    col1, col2 = st.columns(2)
    with col1:
        x0_input = st.number_input(Cfg.LBL_X0, value=Cfg.DEF_X0)
    with col2:
        x1_input = st.number_input("Initial x₁", value=Cfg.DEF_X0 + 0.5)

    with st.spinner("🔄 Calculating..."):
        if st.button("Find Root", type="primary"):
            res = NumericalSolvers.secant_method(func_input, x0_input, x1_input, tol, max_iter)
            st.session_state["sec_data"] = {"res": res, "method": method}

    if "sec_data" in st.session_state and st.session_state["sec_data"]["method"] == method:
        res = st.session_state["sec_data"]["res"]

        st.markdown("### 🎯 Results")
        if res.get(Cfg.RES_SUCCESS):
            root = res[Cfg.RES_HISTORY][-1]
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Status", "✓ Root Found", f"Iterations: {len(res[Cfg.RES_HISTORY])}", "success")
            with col2:
                display_card("Root", f"x = {root:.8f}", "x value", "info")
            with col3:
                error = res[Cfg.RES_ERRORS][-1] if res[Cfg.RES_ERRORS] else 0
                display_card("Error", f"{error:.2e}", "Target tolerance reached", "info")
        else:
            display_card("Status", "✗ No Convergence", res[Cfg.RES_MSG], "error")

        if res.get(Cfg.RES_ITER_DATA):
            df_res = pd.DataFrame(res[Cfg.RES_ITER_DATA])
            
            tab1, tab2, tab3 = st.tabs(["📋 Iterations", "📉 Convergence", "📝 Homework Mode"])
            
            with tab1:
                st.dataframe(df_res, width="stretch")
                st.download_button(
                    "⬇️ Export CSV",
                    data=df_res.to_csv(index=False).encode("utf-8"),
                    file_name="secant.csv",
                    mime="text/csv",
                    key="download_secant_csv",
                )

            with tab2:
                st.plotly_chart(Plotter.plot_error(res[Cfg.RES_ERRORS], tol), width="stretch", key="secant_error")

            with tab3:
                academic_text = generate_secant_procedure(func_input, res[Cfg.RES_ITER_DATA])
                st.markdown(academic_text)
                st.download_button(
                    "⬇️ Download Procedure (.txt)",
                    data=academic_text.encode("utf-8"),
                    file_name="secant_procedure.txt",
                    mime="text/plain",
                    key="download_secant_procedure",
                )

elif method == Cfg.METHOD_DIFF:
    st.header("Interpolation: Newton's Divided Differences")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
    
    col1, col2 = st.columns(2)
    with col1:
        n_points = st.number_input("Number of points", min_value=2, max_value=10, value=5)
    with col2:
        use_function = st.checkbox("Calculate f(x) automatically", value=False)
    
    if use_function:
        func_fx = st.text_input("Enter f(x) function", value="ln(2*x)", help="Example: ln(2*x), x**2, e^x, sin(x)")
        
        default_x = [1.0, 1.3, 1.6, 1.9, 2.2][:n_points]
        x_vals_input = st.data_editor(
            pd.DataFrame({"x": default_x}),
            num_rows="dynamic",
            key="x_values_editor"
        )
        x_vals = x_vals_input["x"].values
        
        if st.button("Calculate f(x)", type="secondary", key="btn_calc_fx"):
            y_vals = calculate_function_values(func_fx, x_vals)
            if y_vals and not any(np.isnan(v) for v in y_vals):
                st.session_state["y_calculated"] = y_vals
                st.session_state["func_fx"] = func_fx
                st.success(f"f(x) calculated: {y_vals}")
            else:
                st.error("Error calculating f(x). Verify the function.")
        
        if "y_calculated" in st.session_state:
            y_vals = st.session_state["y_calculated"]
            st.write("Calculated f(x) values:", y_vals)
        else:
            y_vals = [0.0] * n_points
    else:
        data = st.data_editor(
            pd.DataFrame({"x": [1.0, 1.3, 1.6, 1.9, 2.2][:n_points], "f(x)": [0.0, 1.0, 4.0, 9.0, 16.0][:n_points]}),
            num_rows="dynamic"
        )
        x_vals = data["x"].values
        y_vals = data["f(x)"].values

    if "diff_result" not in st.session_state:
        st.session_state["diff_result"] = None

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Polynomial", type="primary", key="btn_diff"):
            coef = NumericalSolvers.newton_divided_differences(x_vals, y_vals)

            x_sym = sp.Symbol("x")
            polynomial = coef[0]
            term = 1
            for i in range(1, len(coef)):
                term *= (x_sym - x_vals[i - 1])
                polynomial += coef[i] * term

            n = len(x_vals)
            table = np.zeros((n, n))
            table[:, 0] = y_vals
            for j in range(1, n):
                for i in range(n - j):
                    table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (x_vals[i + j] - x_vals[i])

            st.session_state["diff_result"] = {
                "polynomial": polynomial,
                "coef": coef,
                "x_vals": x_vals,
                "y_vals": y_vals,
                "table": table,
            }

    if st.session_state.get("diff_result"):
        r = st.session_state["diff_result"]
        
        polynomial_latex = sp.latex(r['polynomial'])
        st.markdown(f"**Polynomial:** ${polynomial_latex}$")
        
        polynomial_str = sp.sstr(r['polynomial'])
        polynomial_str = polynomial_str.replace('**', '^').replace('*', '')
        st.code(polynomial_str)
        
        df_table = pd.DataFrame(r['table'], columns=[f"Order {i}" for i in range(len(r['x_vals']))])
        st.subheader("Divided Differences Table")
        st.dataframe(df_table)
        
        with st.expander("📝 Homework Mode: Step-by-Step Procedure", expanded=True):
            md = "### Newton's Divided Differences Procedure\n\n"
            md += "**Given points:**\n\n"
            for i in range(len(r['x_vals'])):
                md += f"- x{i} = {r['x_vals'][i]}, f(x{i}) = {r['y_vals'][i]}\n\n"
            
            md += "---\n\n"
            md += "**Building the divided differences table:**\n\n"
            md += "Divided differences are calculated recursively:\n\n"
            md += "**First column:** $f[x_i] = f(x_i)$\n\n"
            md += r"**Second column:** $f[x_i, x_{i+1}] = \frac{f[x_{i+1}] - f[x_i]}{x_{i+1} - x_i}$" + "\n\n"
            md += r"**Third column:** $f[x_i, x_{i+1}, x_{i+2}] = \frac{f[x_{i+1}, x_{i+2}] - f[x_i, x_{i+1}]}{x_{i+2} - x_i}$" + "\n\n"
            md += "And so on...\n\n"
            md += "---\n\n"
            md += "**Newton's polynomial:**\n\n"
            md += "$P(x) = f[x_0] + f[x_0,x_1](x-x_0) + f[x_0,x_1,x_2](x-x_0)(x-x_1) + ...$\n\n"
            coef_str = ", ".join([f"{c:.4f}" for c in r['coef']])
            md += f"**Coefficients (divided differences):** [{coef_str}]\n\n"
            md += "---\n\n"
            md += "**Interpolating polynomial:**\n\n"
            md += f"${polynomial_latex}$\n\n"
            st.markdown(md)
            st.download_button(
                "⬇️ Download Procedure",
                data=md.encode("utf-8"),
                file_name="divided_differences_procedure.txt",
                mime="text/plain",
                key="download_diff_txt",
            )

elif method == Cfg.METHOD_DERIV:
    st.header("Numerical Differentiation")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_DERIV_FUNC)
    x_eval = st.number_input("Evaluation point (x)", value=Cfg.DEF_INTEGR_A + 1.0)
    h = st.number_input("Step (h)", value=0.001, format="%f")

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Derivative", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")

            forward = NumericalSolvers.forward_difference_2points(f_num, x_eval, h)
            backward = NumericalSolvers.backward_difference_2points(f_num, x_eval, h)
            central_3 = NumericalSolvers.three_point_central(f_num, x_eval, h)
            central_5 = NumericalSolvers.five_point_central(f_num, x_eval, h)

            try:
                exact = float(sp.diff(f_expr, x_sym).subs(x_sym, x_eval))
            except:
                exact = "N/A"

            st.subheader("Results")
            df = pd.DataFrame({
                "Method": ["Forward (2 points)", "Backward (2 points)", "Central (3 points)", "Central (5 points)"],
                "Approximation": [forward, backward, central_3, central_5],
                "Error vs exact": [abs(forward - exact) if exact != "N/A" else "N/A",
                                   abs(backward - exact) if exact != "N/A" else "N/A",
                                   abs(central_3 - exact) if exact != "N/A" else "N/A",
                                   abs(central_5 - exact) if exact != "N/A" else "N/A"]
            })
            st.dataframe(df)
            
            st.plotly_chart(Plotter.plot_function(func_input, x_eval - 2, x_eval + 2), width="stretch", key="derivada_funcion")
            
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Export CSV", data=csv, file_name="numerical_derivative.csv", mime="text/csv", key="download_derivada_csv")
            
            if exact != "N/A":
                st.info(f"Exact derivative: {exact}")

            st.session_state["derivative_result"] = {
                "func_input": func_input, "x_eval": x_eval, "h": h,
                "forward": forward, "backward": backward,
                "central_3": central_3, "central_5": central_5, "exact": exact
            }

    if "derivative_result" in st.session_state and st.session_state["derivative_result"]:
        from src.solvers import format_function_latex
        r = st.session_state["derivative_result"]
        with st.expander("📝 Homework Mode: Step-by-Step Procedure", expanded=True):
            md = "### Numerical Differentiation Procedure\n\n"
            md += f"**Function:** $f(x) = {format_function_latex(r['func_input'])}$\n\n"
            md += f"**Evaluation point:** $x = {r['x_eval']}$\n\n"
            md += f"**Step:** $h = {r['h']}$\n\n"
            md += "---\n\n"
            md += "**1. Forward difference formula (2 points):**\n\n"
            md += r"$f'(x) \approx \frac{f(x+h) - f(x)}{h}$" + "\n\n"
            md += f"Substituting: $f'({r['x_eval']}) = {r['forward']:.6f}$\n\n"
            md += "---\n\n"
            md += "**2. Backward difference formula (2 points):**\n\n"
            md += r"$f'(x) \approx \frac{f(x) - f(x-h)}{h}$" + "\n\n"
            md += f"Substituting: $f'({r['x_eval']}) = {r['backward']:.6f}$\n\n"
            md += "---\n\n"
            md += "**3. Central difference formula (3 points):**\n\n"
            md += r"$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$" + "\n\n"
            md += f"Substituting: $f'({r['x_eval']}) = {r['central_3']:.6f}$\n\n"
            md += "---\n\n"
            md += "**4. Central difference formula (5 points):**\n\n"
            md += r"$f'(x) \approx \frac{f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)}{12h}$" + "\n\n"
            md += f"Substituting: $f'({r['x_eval']}) = {r['central_5']:.6f}$\n\n"
            if r['exact'] != "N/A":
                md += f"**Exact value:** $f'({r['x_eval']}) = {r['exact']}$\n\n"
            st.markdown(md)
            st.download_button("⬇️ Download Procedure", data=md.encode("utf-8"), file_name="derivative_procedure.txt", mime="text/plain", key="download_derivada_proc")

elif method == Cfg.METHOD_TRAP:
    st.header("Composite Trapezoidal Method")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
        if method in Cfg.METHOD_ERRORS:
            st.markdown("### ⚠️ Common Errors")
            for err in Cfg.METHOD_ERRORS[method]:
                st.markdown(f"- {err}")
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_INTEGR_FUNC)
    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Lower limit (a)", value=Cfg.DEF_INTEGR_A)
    with col2:
        b = st.number_input("Upper limit (b)", value=Cfg.DEF_INTEGR_B)
    n_sub = st.number_input("Number of subintervals (n)", min_value=1, value=Cfg.DEF_N_SUB, step=1)

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Integral", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")

            result = NumericalSolvers.composite_trapezoid(f_num, a, b, n_sub)
            st.session_state["trapezoid_result"] = {
                "result": result,
                "a": a, "b": b, "n": n_sub,
                "func_str": func_input, "f_expr": f_expr
            }

    if "trapezoid_result" in st.session_state:
        r = st.session_state["trapezoid_result"]
        
        st.markdown("### 🎯 Results")
        try:
            exact = float(sp.integrate(r["f_expr"], (x_sym, r["a"], r["b"])))
            error = abs(r["result"] - exact)
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Approximated Integral", f"{r['result']:.6f}", "Composite Trapezoid", "info")
            with col2:
                display_card("Exact Integral", f"{exact:.6f}", "True value", "success")
            with col3:
                display_card("Error", f"{error:.6e}", "Difference", "warning")
            exact_val = exact
        except:
            display_card("Approximated Integral", f"{r['result']:.6f}", "Could not calculate exact", "info")
            exact_val = None
        
        tab1, tab2, tab3 = st.tabs(["📈 Plot", "📋 Points Table", "📝 Homework Mode"])
        
        with tab1:
            st.plotly_chart(Plotter.plot_integration_area(r["func_str"], r["a"], r["b"]), width="stretch", key="trapezoid_plot")
        
        with tab2:
            h = (r["b"] - r["a"]) / r["n"]
            points = []
            for i in range(r["n"] + 1):
                x_i = r["a"] + i * h
                try:
                    y_i = float(r["f_expr"].subs(x_sym, x_i))
                except:
                    y_i = 0
                points.append({"x": x_i, "f(x)": y_i})
            df_points = pd.DataFrame(points)
            st.dataframe(df_points)
        
        with tab3:
            text = generate_trapezoid_procedure(r["func_str"], r["a"], r["b"], r["n"], r["result"], exact_val)
            st.markdown(text)
            st.download_button("⬇️ Download Procedure (.txt)", data=text.encode("utf-8"), file_name="trapezoid_procedure.txt", mime="text/plain", key="download_trapezoid_txt")

elif method == Cfg.METHOD_SIMPSON:
    st.header("Simpson 1/3 Formula")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
        if method in Cfg.METHOD_ERRORS:
            st.markdown("### ⚠️ Common Errors")
            for err in Cfg.METHOD_ERRORS[method]:
                st.markdown(f"- {err}")
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_INTEGR_FUNC)
    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Lower limit (a)", value=Cfg.DEF_INTEGR_A)
    with col2:
        b = st.number_input("Upper limit (b)", value=Cfg.DEF_INTEGR_B)
    n_sub = st.number_input("Number of subintervals (n, must be even)", min_value=2, value=Cfg.DEF_N_SUB, step=2)

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Integral", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")

            result = NumericalSolvers.simpson_1_3(f_num, a, b, n_sub)
            st.session_state["simpson13_result"] = {
                "result": result, "a": a, "b": b, "n": n_sub,
                "func_str": func_input, "f_expr": f_expr
            }

    if "simpson13_result" in st.session_state:
        r = st.session_state["simpson13_result"]
        
        st.markdown("### 🎯 Results")
        try:
            exact = float(sp.integrate(r["f_expr"], (x_sym, r["a"], r["b"])))
            error = abs(r["result"] - exact)
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Approximated Integral", f"{r['result']:.6f}", "Simpson 1/3", "info")
            with col2:
                display_card("Exact Integral", f"{exact:.6f}", "True value", "success")
            with col3:
                display_card("Error", f"{error:.6e}", "Difference", "warning")
            exact_val = exact
        except:
            display_card("Approximated Integral", f"{r['result']:.6f}", "Could not calculate exact", "info")
            exact_val = None
        
        tab1, tab2, tab3 = st.tabs(["📈 Plot", "📋 Subintervals", "📝 Homework Mode"])
        
        with tab1:
            st.plotly_chart(Plotter.plot_integration_area(r["func_str"], r["a"], r["b"]), width="stretch", key="simpson13_plot")
        
        with tab2:
            h = (r["b"] - r["a"]) / r["n"]
            points = []
            for i in range(r["n"] + 1):
                x_i = r["a"] + i * h
                try:
                    y_i = float(r["f_expr"].subs(x_sym, x_i))
                except:
                    y_i = 0
                points.append({"x": x_i, "f(x)": y_i})
            df_points = pd.DataFrame(points)
            st.dataframe(df_points)
        
        with tab3:
            text = generate_simpson_13_procedure(r["func_str"], r["a"], r["b"], r["n"], r["result"], exact_val)
            st.markdown(text)
            st.download_button("⬇️ Download Procedure (.txt)", data=text.encode("utf-8"), file_name="simpson13_procedure.txt", mime="text/plain", key="download_simpson13_txt")

elif method == Cfg.METHOD_SIMPSON_38:
    st.header("Simpson 3/8 Formula")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
        if method in Cfg.METHOD_ERRORS:
            st.markdown("### ⚠️ Common Errors")
            for err in Cfg.METHOD_ERRORS[method]:
                st.markdown(f"- {err}")
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_INTEGR_FUNC)
    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Lower limit (a)", value=Cfg.DEF_INTEGR_A)
    with col2:
        b = st.number_input("Upper limit (b)", value=Cfg.DEF_INTEGR_B)
    n_sub = st.number_input("Number of subintervals (n, multiple of 3)", min_value=3, value=6, step=3)

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Integral", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")

            result = NumericalSolvers.simpson_3_8(f_num, a, b, n_sub)
            st.session_state["simpson38_result"] = {
                "result": result, "a": a, "b": b, "n": n_sub,
                "func_str": func_input, "f_expr": f_expr
            }

    if "simpson38_result" in st.session_state:
        r = st.session_state["simpson38_result"]
        
        st.markdown("### 🎯 Results")
        try:
            exact = float(sp.integrate(r["f_expr"], (x_sym, r["a"], r["b"])))
            error = abs(r["result"] - exact)
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Approximated Integral", f"{r['result']:.6f}", "Simpson 3/8", "info")
            with col2:
                display_card("Exact Integral", f"{exact:.6f}", "True value", "success")
            with col3:
                display_card("Error", f"{error:.6e}", "Difference", "warning")
            exact_val = exact
        except:
            display_card("Approximated Integral", f"{r['result']:.6f}", "Could not calculate exact", "info")
            exact_val = None
        
        tab1, tab2, tab3 = st.tabs(["📈 Plot", "📋 Points", "📝 Homework Mode"])
        
        with tab1:
            st.plotly_chart(Plotter.plot_integration_area(r["func_str"], r["a"], r["b"]), width="stretch", key="simpson38_plot")
        
        with tab2:
            h = (r["b"] - r["a"]) / r["n"]
            points = [{"x": r["a"] + i * h, "f(x)": float(r["f_expr"].subs(x_sym, r["a"] + i * h))} for i in range(r["n"] + 1)]
            st.dataframe(pd.DataFrame(points))
        
        with tab3:
            text = generate_simpson_13_procedure(r["func_str"], r["a"], r["b"], r["n"], r["result"], exact_val)
            st.markdown(text)
            st.download_button("⬇️ Download (.txt)", data=text.encode("utf-8"), file_name="simpson38_procedure.txt", mime="text/plain", key="download_simpson38_txt")

elif method == Cfg.METHOD_ROMBERG:
    st.header("Romberg Method")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_INTEGR_FUNC)
    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Lower limit (a)", value=Cfg.DEF_INTEGR_A)
    with col2:
        b = st.number_input("Upper limit (b)", value=Cfg.DEF_INTEGR_B)
    level = st.number_input("Extrapolation level", min_value=2, max_value=6, value=4)

    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Integral", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")

            res = NumericalSolvers.romberg(f_num, a, b, level)
            st.session_state["romberg_result"] = {
                "res": res, "a": a, "b": b,
                "func_str": func_input, "f_expr": f_expr
            }

    if "romberg_result" in st.session_state:
        r = st.session_state["romberg_result"]
        
        st.markdown("### 🎯 Results")
        try:
            exact = float(sp.integrate(r["f_expr"], (x_sym, r["a"], r["b"])))
            error = abs(r["res"]['result'] - exact)
            col1, col2, col3 = st.columns(3)
            with col1:
                display_card("Romberg Integral", f"{r['res']['result']:.8f}", "Extrapolation", "info")
            with col2:
                display_card("Exact Integral", f"{exact:.6f}", "True value", "success")
            with col3:
                display_card("Error", f"{error:.6e}", "Difference", "warning")
            exact_val = exact
        except:
            display_card("Romberg Integral", f"{r['res']['result']:.8f}", "Could not calculate exact", "info")
            exact_val = None
        
        tab1, tab2, tab3 = st.tabs(["📈 Plot", "📋 Romberg Table", "📝 Homework Mode"])
        
        with tab1:
            st.plotly_chart(Plotter.plot_integration_area(r["func_str"], r["a"], r["b"]), width="stretch", key="romberg_plot")
        
        with tab2:
            df_romberg = pd.DataFrame(r["res"]["table"])
            st.dataframe(df_romberg)
        
        with tab3:
            text = generate_romberg_procedure(r["func_str"], r["a"], r["b"], r["res"]["table"])
            st.markdown(text)
            st.download_button("⬇️ Download (.txt)", data=text.encode("utf-8"), file_name="romberg_procedure.txt", mime="text/plain", key="download_romberg_txt")

elif method == Cfg.METHOD_DERIV_ORDER:
    st.header("Higher Order Derivatives")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
    
    func_input = st.text_input(Cfg.LBL_FUNC, value=Cfg.DEF_DERIV_FUNC)
    x_eval = st.number_input("Evaluation point (x)", value=1.0)
    h = st.number_input("Step (h)", value=0.001, format="%f")
    order = st.selectbox("Derivative order", [2, 3, 4], index=2)
    
    with st.spinner("🔄 Calculating..."):
        if st.button("Calculate Derivative", type="primary"):
            x_sym = sp.Symbol("x")
            f_expr = sp.sympify(preprocess_function(func_input))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")
            
            if order == 2:
                approx = NumericalSolvers.second_derivative_central(f_num, x_eval, h)
                name = "Second Derivative"
            elif order == 3:
                approx = NumericalSolvers.third_derivative_central(f_num, x_eval, h)
                name = "Third Derivative"
            else:
                approx = NumericalSolvers.fourth_derivative_central(f_num, x_eval, h)
                name = "Fourth Derivative"
            
            try:
                exact = float(sp.diff(f_expr, x_sym, order).subs(x_sym, x_eval))
                error = abs(approx - exact)
                st.markdown("### 🎯 Results")
                col1, col2, col3 = st.columns(3)
                with col1:
                    display_card(name, f"{approx:.6f}", "Approximated value", "info")
                with col2:
                    display_card(f"{name} Exact", f"{exact:.6f}", "True value", "success")
                with col3:
                    display_card("Error", f"{error:.6e}", "Difference", "warning")
                exact_val = exact
            except:
                st.markdown("### 🎯 Results")
                display_card(name, f"{approx:.6f}", "Could not calculate exact", "info")
                exact_val = None
            
            tab1, tab2 = st.tabs(["📈 Plot", "📝 Homework Mode"])
            
            with tab1:
                st.plotly_chart(Plotter.plot_function(func_input, x_eval - 2, x_eval + 2), width="stretch", key="higher_deriv_plot")
            
            with tab2:
                methods_map = {"2": "Second Derivative", "3": "Third Derivative", "4": "Fourth Derivative"}
                text = generate_derivation_procedure(func_input, x_eval, h, [methods_map[str(order)]], [approx], exact_val if exact_val else "N/A")
                st.markdown(text)
                st.download_button("⬇️ Download (.txt)", data=text.encode("utf-8"), file_name="higher_derivative_procedure.txt", mime="text/plain", key="download_higher_deriv_txt")

elif method == Cfg.METHOD_NR_MULTI:
    st.header("Multivariate Newton-Raphson")
    
    with st.expander("📚 View Method Theory", expanded=False):
        st.markdown(Cfg.METHOD_THEORY.get(method, ""))
    
    st.markdown("Enter a system of non-linear equations (use x0, x1, ... as variables)")
    
    n_vars = st.number_input("Number of variables/equations", min_value=2, max_value=5, value=Cfg.DEF_NR_MULTI_VARS)
    
    funcs_input = []
    for i in range(n_vars):
        defaults = [
            "x0**2 + x1**2 - 4",
            "x0 - x1**2 + 1"
        ]
        default = defaults[i] if i < len(defaults) else f"x{i}**2 - x{i-1} - 1"
        funcs_input.append(st.text_input(f"f{i}(x0,...,x{n_vars-1})", value=default))
    
    x0_vals = [st.number_input(f"Initial x{i}", value=Cfg.DEF_NR_MULTI_X0) for i in range(n_vars)]
    x0 = np.array(x0_vals)
    
    with st.spinner("🔄 Calculating..."):
        if st.button("Solve System", type="primary"):
            res = NumericalSolvers.newton_raphson_multivariable(funcs_input, x0, tol, max_iter)
            st.session_state["nr_multi_data"] = {"res": res, "method": method}
    
    if "nr_multi_data" in st.session_state and st.session_state["nr_multi_data"]["method"] == method:
        res = st.session_state["nr_multi_data"]["res"]
        
        if res.get(Cfg.RES_SUCCESS):
            st.success(f"{res[Cfg.RES_MSG]} Solution: {res[Cfg.RES_SOL]}")
        else:
            st.error(res[Cfg.RES_MSG])
        
        if res.get(Cfg.RES_ITER_DATA):
            df_res = pd.DataFrame(res[Cfg.RES_ITER_DATA])
            st.dataframe(df_res, width="stretch")
            
            st.plotly_chart(Plotter.plot_error(res[Cfg.RES_ERRORS], tol), width="stretch", key="nr_multi_error")
            
            export_csv = df_res.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download CSV", data=export_csv, file_name="nr_multivariable.csv", mime="text/csv", key="nr_multi_csv")
            
            with st.expander("📝 Homework Mode: Step-by-Step Procedure", expanded=True):
                from src.solvers import format_function_latex
                md = "### Multivariate Newton-Raphson Procedure\n\n"
                md += "**System of equations:**\n\n"
                for i, f in enumerate(funcs_input):
                    md += f"$f_{i}(x_0,...,x_{{n-1}}) = {format_function_latex(f)}$\n\n"
                
                md += f"**Initial values:** $x^{(0)} = {x0}$\n\n"
                md += "---\n\n"
                md += "**Iteration formula:**\n\n"
                md += "$x^{(k+1)} = x^{(k)} - J^{-1}(x^{(k)}) \\cdot F(x^{(k)})$\n\n"
                md += "where $J$ is the Jacobian and $F$ is the vector of functions.\n\n"
                md += "---\n\n"
                md += "**Iterations:**\n\n"
                for idx, step in enumerate(res[Cfg.RES_ITER_DATA]):
                    md += f"**Iteration {idx + 1}:** Error = {step['Error']:.6e}\n\n"
                    md += f"Solution: "
                    for i in range(n_vars):
                        md += f"x{i} = {step.get(f'x_{i}', 0):.6f}  "
                    md += "\n\n"
                
                md += f"**Final solution:** $x = {res[Cfg.RES_SOL]}$\n\n"
                st.markdown(md)
                st.download_button("⬇️ Download Procedure", data=md.encode("utf-8"), file_name="nr_multi_procedure.txt", mime="text/plain", key="nr_multi_proc_txt")