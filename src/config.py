class AppConfig:
    LAYOUT = "wide"
    PAGE_TITLE = "Numerical Methods"
    PAGE_ICON = "🧮"

    MAIN_TITLE = "🧮 Numerical Methods Solver"
    SIDEBAR_TITLE = "Select Method"
    HEADER_PARAMS = "Configuration Parameters"
    BTN_CALCULATE = "Execute Method"

    LBL_DIM = "System Dimension (n)"
    LBL_TOL = "Tolerance (Tol)"
    LBL_MAX_ITER = "Maximum Iterations"
    LBL_OMEGA = r"Relaxation Parameter ($\omega$)"
    LBL_FUNC = "Enter function $f(x)$"
    LBL_X0 = "Initial Value ($x_0$)"
    LBL_H = "Step (h)"

    DEF_TOL = 1e-6
    DEF_MAX_ITER = 150
    DEF_OMEGA = 0.12
    DEF_FUNC = "x**4 - 3*x**3 + 2*x**2 - x + 1"
    DEF_X0 = 2.5
    DEF_DERIV_FUNC = "x**3 - 2*x**2 + 4*x - 1"
    DEF_INTEGR_FUNC = "x**3 - 2*x**2 + x"
    DEF_INTEGR_A = 0.0
    DEF_INTEGR_B = 2.0
    DEF_N_SUB = 6
    DEF_NR_MULTI_VARS = 2
    DEF_NR_MULTI_X0 = 0.5

    METHOD_GS = "Gauss-Seidel"
    METHOD_RICH = "Richardson"
    METHOD_NR = "Newton-Raphson"
    METHOD_SECANT = "Secant"
    METHOD_DIFF = "Divided Differences"
    METHOD_DERIV = "Numerical Differentiation"
    METHOD_TRAP = "Trapezoidal"
    METHOD_SIMPSON = "Simpson 1/3"
    METHOD_SIMPSON_38 = "Simpson 3/8"
    METHOD_ROMBERG = "Romberg"
    METHOD_DERIV_ORDER = "Higher Order Derivatives"
    METHOD_NR_MULTI = "Multivariate Newton-Raphson"
    METHODS_LIST = [
        METHOD_GS, METHOD_RICH, METHOD_NR, METHOD_SECANT,
        METHOD_DIFF, METHOD_DERIV, METHOD_TRAP, METHOD_SIMPSON,
        METHOD_SIMPSON_38, METHOD_ROMBERG, METHOD_DERIV_ORDER, METHOD_NR_MULTI
    ]

    METHOD_CATEGORIES = {
        "📊 Linear Equation Systems": [METHOD_GS, METHOD_RICH],
        "🔍 Equation Roots": [METHOD_NR, METHOD_SECANT],
        "📈 Interpolation": [METHOD_DIFF],
        "📉 Numerical Differentiation": [METHOD_DERIV, METHOD_DERIV_ORDER],
        "∫ Numerical Integration": [METHOD_TRAP, METHOD_SIMPSON, METHOD_SIMPSON_38, METHOD_ROMBERG],
        "🔢 Non-Linear Systems": [METHOD_NR_MULTI],
    }

    METHOD_DESCRIPTIONS = {
        METHOD_GS: "Iterative method for linear equation systems. Decomposes matrix and solves iteratively.",
        METHOD_RICH: "Stationary iteration method for linear systems. Uses relaxation parameter ω.",
        METHOD_NR: "Iterative method for finding roots. Uses the tangent of the function.",
        METHOD_SECANT: "Similar to Newton but uses finite difference instead of exact derivative.",
        METHOD_DIFF: "Polynomial interpolation using Newton's divided differences table.",
        METHOD_DERIV: "Derivative approximation using finite differences (forward, backward, central).",
        METHOD_TRAP: "Approximates integral using trapezoids. Subdivides interval into n parts.",
        METHOD_SIMPSON: "Uses second degree polynomials to approximate. Requires even number of subintervals.",
        METHOD_SIMPSON_38: "Simpson's formula with 3/8. Requires multiples of 3 subintervals.",
        METHOD_ROMBERG: "Richardson extrapolation for high precision.",
        METHOD_DERIV_ORDER: "Computes 2nd, 3rd and 4th derivatives using central difference formulas.",
        METHOD_NR_MULTI: "Solves non-linear equation systems using Jacobian.",
    }

    METHOD_THEORY = {
        METHOD_GS: r"""
### Theory: Gauss-Seidel Method

**Procedure:**
1. Solve each variable from its corresponding equation
2. Use new values immediately to compute next variables
3. Repeat until convergence

**Formula:**
$$x_i^{(k+1)} = \frac{b_i - \sum_{j \neq i} a_{ij} x_j^{(k+1)}}{a_{ii}}$$

**Convergence:** If matrix is diagonally dominant or symmetric positive definite.
""",
        METHOD_RICH: r"""
### Theory: Richardson Method

**Procedure:**
1. Rewrite system as $x = Tx + c$
2. Iterate: $x^{(k+1)} = x^{(k)} + \omega(b - Ax^{(k)})$

**Formula:**
$$x^{(k+1)} = x^{(k)} + \omega(b - Ax^{(k)})$$

Where $\omega$ is the relaxation parameter. Optimal values: $\omega \in (0, 1)$ for SPD matrices.
""",
        METHOD_NR: r"""
### Theory: Newton-Raphson

**Procedure:**
1. Choose initial value $x_0$
2. Calculate tangent at current point
3. Where tangent crosses x-axis is next approximation
4. Repeat until convergence

**Formula:**
$$x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}$$

**Advantage:** Quadratic convergence. **Requirement:** $f'(x) \neq 0$
""",
        METHOD_SECANT: r"""
### Theory: Secant Method

**Procedure:**
1. Use two initial points
2. Draw secant line between them
3. Where it crosses x-axis is next approximation

**Formula:**
$$x_{k+1} = x_k - f(x_k) \frac{x_k - x_{k-1}}{f(x_k) - f(x_{k-1})}$$

**Advantage:** No derivative required. **Convergence:** Superlinear (~1.618).
""",
        METHOD_DIFF: r"""
### Theory: Newton's Divided Differences

**Procedure:**
1. Build divided differences table
2. Use coefficients to form polynomial

**Formula:**
$$P(x) = f[x_0] + f[x_0,x_1](x-x_0) + f[x_0,x_1,x_2](x-x_0)(x-x_1) + \dots$$

**Advantage:** Add points without recalculating entire polynomial.
""",
        METHOD_DERIV: r"""
### Theory: Numerical Differentiation

**Forward Differences:**
$$f'(x) \approx \frac{f(x+h) - f(x)}{h}$$

**Backward Differences:**
$$f'(x) \approx \frac{f(x) - f(x-h)}{h}$$

**Central Differences (3 points):**
$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$$

**Central Differences (5 points):**
$$f'(x) \approx \frac{f(x-2h) - 8f(x-h) + 8f(x+h) - f(x+2h)}{12h}$$
""",
        METHOD_TRAP: r"""
### Theory: Trapezoidal Rule

**Procedure:**
1. Divide interval $[a,b]$ into $n$ subintervals
2. Approximate each subinterval with a trapezoid
3. Sum all areas

**Formula:**
$$\int_a^b f(x)dx \approx \frac{h}{2}[f(x_0) + 2\sum_{i=1}^{n-1} f(x_i) + f(x_n)]$$

**Error:** $-\frac{(b-a)h^2}{12}f''(\xi)$
""",
        METHOD_SIMPSON: r"""
### Theory: Simpson 1/3

**Procedure:**
1. Take three points $(a, m, b)$
2. Approximate with second degree polynomial
3. Repeat on each pair of subintervals

**Formula:**
$$\int_a^b f(x)dx \approx \frac{h}{3}[f(a) + 4f(m) + f(b)]$$

**Requirement:** $n$ must be even. **Error:** $-\frac{(b-a)h^4}{180}f^{(4)}(\xi)$
""",
        METHOD_SIMPSON_38: r"""
### Theory: Simpson 3/8

**Procedure:**
1. Use four equally spaced points
2. Third degree polynomial

**Formula:**
$$\int_a^b f(x)dx \approx \frac{3h}{8}[f(x_0) + 3f(x_1) + 3f(x_2) + f(x_3)]$$

**Requirement:** $n$ multiple of 3. **Error:** $-\frac{(b-a)h^4}{80}f^{(4)}(\xi)$
""",
        METHOD_ROMBERG: r"""
### Theory: Romberg Method

**Procedure:**
1. Calculate approximations with different number of subintervals
2. Apply Richardson extrapolation
3. Repeat until desired precision

**Formula:**
$$R_{k+1,j} = \frac{4^j R_{k+1,j-1} - R_{k,j-1}}{4^j - 1}$$

**Advantage:** High precision with little computational effort.
""",
        METHOD_DERIV_ORDER: r"""
### Theory: Higher Order Derivatives

**Second derivative (central):**
$$f''(x) \approx \frac{f(x-h) - 2f(x) + f(x+h)}{h^2}$$

**Third derivative (central):**
$$f'''(x) \approx \frac{f(x-2h) - 2f(x-h) + 2f(x+h) - f(x+2h)}{2h^3}$$

**Fourth derivative (central):**
$$f^{(4)}(x) \approx \frac{f(x-2h) - 4f(x-h) + 6f(x) - 4f(x+h) + f(x+2h)}{h^4}$$
""",
        METHOD_NR_MULTI: r"""
### Theory: Multivariate Newton-Raphson

**Procedure:**
1. Define system of equations $F(x) = 0$
2. Calculate Jacobian $J$
3. Iterate: $x^{(k+1)} = x^{(k)} - J^{-1}F(x^{(k)})$

**Vector formula:**
$$x^{(k+1)} = x^{(k)} - J^{-1}(x^{(k)}) \cdot F(x^{(k)})$$

**Convergence:** Local quadratic if Jacobian is non-singular.
""",
    }

    METHOD_ERRORS = {
        METHOD_GS: [
            "Matrix not diagonally dominant → may not converge",
            "Division by zero if aᵢᵢ = 0",
            "Choice of x₀ far from solution",
        ],
        METHOD_RICH: [
            "ω too large → diverges",
            "ω too small → slow convergence",
            "Matrix not positive definite → uncertain convergence",
        ],
        METHOD_NR: [
            "f'(xₖ) = 0 → division by zero",
            "Critical point where derivative is zero",
            "Inflection point causing oscillation",
        ],
        METHOD_SECANT: [
            "f(xₖ) = f(xₖ₋₁) → division by zero",
            "Initial values too close → slow progress",
            "Multiple root → slow convergence",
        ],
        METHOD_TRAP: [
            "Function not integrable on interval",
            "n too small → poor approximation",
            "Discontinuities in function",
        ],
        METHOD_SIMPSON: [
            "n odd → automatically adjusted",
            "Function not smooth → large error",
            "Discontinuity points",
        ],
    }

    RES_SUCCESS = "success"
    RES_MSG = "message"
    RES_SOL = "solution"
    RES_ERRORS = "errors"
    RES_HISTORY = "history"
    RES_ITER_DATA = "iteration_data"
    RES_F_EVAL = "f_eval"

    ERR_DIM = "Matrix A must be square and vector b must match in dimension."
    ERR_ZERO_DIAG = "Matrix A has zeros on its diagonal. The method will fail."
    WARN_DOMINANT = (
        "⚠️ Matrix is not strictly diagonally dominant. May not converge."
    )
    WARN_SPECTRAL = (
        "🚨 CRITICAL ALERT: Spectral radius ρ(T) ≥ 1. Method will DIVERGE."
    )
    ERR_FUNC_PARSE = "Error evaluating function. Check syntax."
    ERR_ZERO_DERIV = "Derivative is zero. Method fails."
    ERR_NO_CONV = "Method reached maximum iterations without converging."
    MSG_SUCCESS = "Successful convergence."

    LBL_STEP_BY_STEP = "View step-by-step breakdown (Iteration Table)"
    LBL_PLOT_TITLE = "Error Convergence"
    LBL_PLOT_X = "Iteration"
    LBL_PLOT_Y = "Absolute Error"
    PLOT_SCALE = "log"