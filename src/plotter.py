import plotly.graph_objects as go
import numpy as np
import sympy as sp


class Plotter:
    @staticmethod
    def plot_error(errors: list, tol: float = None) -> go.Figure:
        fig = go.Figure()

        x_axis = list(range(1, len(errors) + 1))

        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=errors,
                mode="lines+markers",
                name="Absolute Error",
                line=dict(color="#00d2ff", width=3),
                marker=dict(size=10, color="#00d2ff", line=dict(width=2, color="white")),
                fill="tozeroy",
                fillcolor="rgba(0, 210, 255, 0.15)",
                hovertemplate="Iteration: %{x}<br>Error: %{y:.2e}<extra></extra>",
            )
        )

        if tol is not None:
            fig.add_trace(
                go.Scatter(
                    x=[1, len(errors)],
                    y=[tol, tol],
                    mode="lines",
                    name=f"Tolerance ({tol:.0e})",
                    line=dict(color="#ff007f", width=2, dash="dashdot"),
                    hovertemplate="Tolerance: %{y:.2e}<extra></extra>",
                )
            )

        fig.update_layout(
            title=dict(
                text="📉 Error Convergence",
                font=dict(size=20, color="white")
            ),
            xaxis_title="Iteration (k)",
            yaxis_title="|Error| (log scale)",
            yaxis_type="log",
            template="plotly_dark",
            hovermode="x unified",
            height=650,
            margin=dict(l=60, r=40, t=60, b=50),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(0,0,0,0.5)",
                font=dict(color="white"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.2)",
        )
        fig.update_xaxes(dtick=1, gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
        return fig

    @staticmethod
    def plot_nr_step(history: list, f_eval, step: dict) -> go.Figure:
        x_k, fx_k, dfx_k, x_new = (
            step["x_k"],
            step["f(x_k)"],
            step["f'(x_k)"],
            step["x_{k+1}"],
        )

        x_min, x_max = min(history) - 2, max(history) + 2
        x_vals = np.linspace(x_min, x_max, 500)
        y_vals = f_eval(x_vals)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines",
                name="f(x)",
                line=dict(color="#00d2ff", width=3),
                fill="tozeroy",
                fillcolor="rgba(0, 210, 255, 0.15)",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[x_k],
                y=[fx_k],
                mode="markers",
                name=f"x₀ = {x_k:.4f}",
                marker=dict(size=14, color="#ff4444", line=dict(width=2, color="white")),
            )
        )

        y_tangent = dfx_k * (x_vals - x_k) + fx_k
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_tangent,
                mode="lines",
                name="Tangent",
                line=dict(color="#ffaa00", width=2, dash="dash"),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[x_new],
                y=[0],
                mode="markers",
                name=f"x₁ = {x_new:.4f}",
                marker=dict(size=16, color="#00ff88", symbol="star", 
                          line=dict(width=2, color="white")),
            )
        )

        fig.add_hline(y=0, line_color="white", line_width=1)

        y_min, y_max = min(y_vals), max(y_vals)
        y_range = y_max - y_min
        
        fig.update_layout(
            title=dict(
                text=f"Newton-Raphson: Iteration",
                font=dict(size=20, color="white")
            ),
            yaxis_range=[y_min - 0.1*y_range, y_max + 0.1*y_range],
            template="plotly_dark",
            height=700,
            margin=dict(l=60, r=40, t=60, b=50),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(0,0,0,0.5)",
                font=dict(color="white"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.2)",
        )
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
        return fig

    @staticmethod
    def plot_3d_planes(A: np.ndarray, b: np.ndarray, sol: np.ndarray) -> go.Figure:
        fig = go.Figure()

        range_val = max(3, max(abs(sol)) * 0.5)
        x = np.linspace(sol[0] - range_val, sol[0] + range_val, 15)
        y = np.linspace(sol[1] - range_val, sol[1] + range_val, 15)
        X, Y = np.meshgrid(x, y)

        colorscales = ["Blues", "Reds", "Greens"]

        for i in range(3):
            Z = (b[i] - A[i, 0] * X - A[i, 1] * Y) / (A[i, 2] + 1e-12)
            fig.add_trace(
                go.Surface(
                    x=X,
                    y=Y,
                    z=Z,
                    colorscale=colorscales[i],
                    opacity=0.75,
                    showscale=False,
                    name=f"Equation {i + 1}",
                )
            )

        fig.add_trace(
            go.Scatter3d(
                x=[sol[0]],
                y=[sol[1]],
                z=[sol[2]],
                mode="markers+text",
                marker=dict(size=12, color="#ffaa00", line=dict(color="white", width=2)),
                text=[f"({sol[0]:.2f}, {sol[1]:.2f}, {sol[2]:.2f})"],
                textposition="top center",
                name="Solution",
            )
        )

        fig.update_layout(
            title=dict(
                text="3x3 System: Plane Intersection",
                font=dict(size=20, color="white")
            ),
            scene=dict(
                xaxis_title="x₁",
                yaxis_title="x₂",
                zaxis_title="x₃",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
                xaxis=dict(backgroundcolor="rgba(0,0,0,0.5)", gridcolor="rgba(255,255,255,0.2)"),
                yaxis=dict(backgroundcolor="rgba(0,0,0,0.5)", gridcolor="rgba(255,255,255,0.2)"),
                zaxis=dict(backgroundcolor="rgba(0,0,0,0.5)", gridcolor="rgba(255,255,255,0.2)"),
            ),
            margin=dict(l=0, r=0, b=0, t=50),
            height=800,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    @staticmethod
    def plot_function(func_str: str, x_min: float = -10, x_max: float = 10, num_points: int = 500) -> go.Figure:
        from .solvers import preprocess_function
        x_sym = sp.Symbol("x")
        try:
            f_expr = sp.sympify(preprocess_function(func_str))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")
        except:
            return None
        
        x_vals = np.linspace(x_min, x_max, num_points)
        try:
            y_vals = f_num(x_vals)
            y_vals = np.where(np.isnan(y_vals) | np.isinf(y_vals), np.nan, y_vals)
        except:
            return None
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=x_vals, 
            y=y_vals, 
            mode="lines", 
            name="f(x)",
            line=dict(color="#00d2ff", width=3),
            fill="tozeroy",
            fillcolor="rgba(0, 210, 255, 0.15)",
        ))
        
        fig.add_hline(y=0, line_color="white", line_width=1)
        fig.add_vline(x=0, line_color="white", line_width=1)
        
        fig.update_layout(
            title=dict(
                text=f"📈 f(x) = {func_str}",
                font=dict(size=20, color="white")
            ),
            xaxis_title="x",
            yaxis_title="f(x)",
            template="plotly_dark",
            height=650,
            margin=dict(l=60, r=40, t=60, b=50),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(0,0,0,0.5)",
                font=dict(color="white"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.2)",
        )
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
        return fig

    @staticmethod
    def plot_integration_area(func_str: str, a: float, b: float, num_points: int = 200) -> go.Figure:
        from .solvers import preprocess_function
        x_sym = sp.Symbol("x")
        try:
            f_expr = sp.sympify(preprocess_function(func_str))
            f_num = sp.lambdify(x_sym, f_expr, "numpy")
        except:
            return None
        
        x_vals = np.linspace(a, b, num_points)
        try:
            y_vals = f_num(x_vals)
            y_vals = np.where(np.isnan(y_vals) | np.isinf(y_vals), 0, y_vals)
        except:
            return None
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=np.concatenate([[a], x_vals, [b]]),
            y=np.concatenate([[0], y_vals, [0]]),
            fill="toself",
            fillcolor="rgba(0, 210, 255, 0.3)",
            name="Area",
            line=dict(color="#00d2ff", width=3),
        ))
        
        fig.add_trace(go.Scatter(
            x=x_vals, 
            y=y_vals, 
            mode="lines", 
            name="f(x)",
            line=dict(color="#00d2ff", width=3),
        ))
        
        fig.add_hline(y=0, line_color="white", line_width=1)
        fig.add_vline(x=a, line_color="#00ff88", line_width=2, line_dash="dash")
        fig.add_vline(x=b, line_color="#00ff88", line_width=2, line_dash="dash")
        
        fig.update_layout(
            title=dict(
                text=f"∫ f(x)dx in [{a}, {b}]",
                font=dict(size=20, color="white")
            ),
            xaxis_title="x",
            yaxis_title="f(x)",
            template="plotly_dark",
            height=650,
            margin=dict(l=60, r=40, t=60, b=50),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(0,0,0,0.5)",
                font=dict(color="white"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.2)",
        )
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
        return fig

    @staticmethod
    def plot_comparison_errors(methods_errors: dict, tol: float = None) -> go.Figure:
        fig = go.Figure()
        colors = ["#00d2ff", "#ff007f", "#00ff88", "#ffaa00", "#aa00ff"]
        
        for idx, (method_name, errors) in enumerate(methods_errors.items()):
            fig.add_trace(go.Scatter(
                x=list(range(1, len(errors) + 1)),
                y=errors,
                mode="lines+markers",
                name=method_name,
                line=dict(color=colors[idx % len(colors)], width=2.5),
                marker=dict(size=8)
            ))
        
        if tol is not None:
            fig.add_hline(y=tol, line_color="#ff007f", line_dash="dash", 
                         name=f"Tolerance ({tol:.0e})")
        
        fig.update_layout(
            title=dict(
                text="📊 Methods Comparison",
                font=dict(size=20, color="white")
            ),
            xaxis_title="Iteration",
            yaxis_title="|Error| (log scale)",
            yaxis_type="log",
            template="plotly_dark",
            hovermode="x unified",
            height=650,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                bgcolor="rgba(0,0,0,0.5)",
                font=dict(color="white"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0.2)",
        )
        fig.update_xaxes(dtick=1, gridcolor="rgba(255,255,255,0.1)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.1)")
        return fig