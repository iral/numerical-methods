# Numerical Methods Solver

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

---

## Project Description

This is a **web application for solving numerical methods problems**, developed with Streamlit. It allows students and educators to visualize and calculate solutions using various numerical methods taught in university courses.

**Universidad de Antioquia** - Faculty of Engineering  
Course: Numerical Methods

---

## Features

### 1. Linear Equation Systems
- **Gauss-Seidel Method**: Iterative method for solving linear systems
- **Richardson Method**: Stationary iteration with relaxation parameter

### 2. Equation Roots
- **Newton-Raphson Method**: Quadratic convergence method
- **Secant Method**: Uses finite differences instead of derivatives

### 3. Interpolation
- **Newton's Divided Differences**: Polynomial interpolation method

### 4. Numerical Differentiation
- Forward, backward, and central differences
- 2nd, 3rd, and 4th order derivatives
- 5-point central formula for higher accuracy

### 5. Numerical Integration
- **Trapezoidal Rule**: Basic composite integration
- **Simpson 1/3**: Parabolic approximation
- **Simpson 3/8**: Three-eighths rule
- **Romberg Method**: Richardson extrapolation for high precision

### 6. Non-Linear Systems
- **Multivariate Newton-Raphson**: For systems of non-linear equations

---

## Installation

```bash
# Create virtual environment
python -m venv .venv

# Activate
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Or use the included virtual environment:

```bash
# Activate included venv
.venv\Scripts\activate
```

---

## Running the App

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

---

## Requirements

```
streamlit>=1.28.0
numpy>=1.24.0
pandas>=2.0.0
sympy>=1.11.0
plotly>=5.15.0
```

---

## How to Use

1. **Select a Category** from the sidebar
2. **Choose a Method** from the dropdown
3. **Enter Parameters** (function, initial values, tolerance, etc.)
4. **Click Calculate** to get results
5. **View Results** in the tabs:
   - Table / Data table
   - Error Convergence
   - Visualization
   - Homework Mode (step-by-step procedure)

---

## Project Structure

```
numerical-methods/
├── app.py                    # Main Streamlit application
├── README.md                 # This file
├── requirements.txt          # Dependencies
└── src/
    ├── __init__.py           # Package initialization
    ├── config.py            # Application configuration
    ├── solvers.py           # Numerical methods implementations
    ├── validators.py       # Matrix and function validation
    ├── plotter.py          # Plotting functions (Plotly)
    ├── errors.py           # Error handling
    ├── function_parser.py   # Function evaluation
    └── ui/
        ├── __init__.py      # UI package
        └── components.py   # UI components
```

---

## Key Features

- **Interactive Matrix Editor**: Dimensions 2-10
- **Real-time Convergence Diagnosis**: Spectral radius calculation
- **Step-by-Step Procedures**: For homework assignments
- **CSV Export**: Export results to CSV
- **Downloadable Procedures**: Text files for homework
- **3D Visualization**: For 3x3 systems
- **Error Plots**: Convergence charts
- **LaTeX Formula Display**: Mathematical notation

---

## Academic Use

This application is designed to help students understand numerical methods by:

- Providing visual feedback of convergence
- Showing step-by-step procedures
- Allowing experimentation with parameters
- Comparing exact vs. numerical results

### Homework Mode

Each method includes a "Homework Mode" tab that generates:
- Step-by-step procedure
- Formula derivations
- Iteration tables
- Error analysis

---

## Technical Details

- **Framework**: Streamlit (web UI)
- **Math Engine**: SymPy (symbolic math), NumPy (numerical)
- **Visualization**: Plotly (interactive charts)
- **Language**: Python 3.9+

### Numerical Methods Implemented

| Method | Type | Convergence |
|-------|------|-------------|
| Gauss-Seidel | Linear Systems | Linear (if dominant) |
| Richardson | Linear Systems | Depends on omega |
| Newton-Raphson | Roots | Quadratic |
| Secant | Roots | Superlinear (~1.618) |
| Divided Differences | Interpolation | - |
| Trapezoidal | Integration | O(h^2) |
| Simpson | Integration | O(h^4) |
| Romberg | Integration | O(h^6) or higher |

---

## License

This project is for educational purposes.

---

## Acknowledgments

To the professors and classmates of the Numerical Methods course at Universidad de Antioquia for their guidance and feedback.