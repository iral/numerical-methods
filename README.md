# Numerical Methods Solver / Solucionador de Métodos Numéricos

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

---

## Project Description / Descripción del Proyecto

This is a **web application for solving numerical methods problems**, developed with Streamlit. It allows students and educators to visualize and calculate solutions using various numerical methods taught in university courses.

Esta es una **aplicación web para resolver problemas de métodos numéricos**, desarrollada con Streamlit. Permite a estudiantes y educadores visualizar y calcular soluciones utilizando varios métodos numéricos enseñados en cursos universitarios.

**Universidad de Antioquia** - Faculty of Engineering / Facultad de Ingeniería  
Course: Numerical Methods / Curso: Métodos Numéricos

---

## Features / Características

### 1. Linear Equation Systems / Sistemas de Ecuaciones Lineales
- **Gauss-Seidel Method**: Iterative method for solving linear systems
- **Richardson Method**: Stationary iteration with relaxation parameter

### 2. Equation Roots / Raíces de Ecuaciones
- **Newton-Raphson Method**: Quadratic convergence method
- **Secant Method**: Uses finite differences instead of derivatives

### 3. Interpolation / Interpolación
- **Newton's Divided Differences**: Polynomial interpolation method

### 4. Numerical Differentiation / Derivación Numérica
- Forward, backward, and central differences
- 2nd, 3rd, and 4th order derivatives
- 5-point central formula for higher accuracy

### 5. Numerical Integration / Integración Numérica
- **Trapezoidal Rule**: Basic composite integration
- **Simpson 1/3**: Parabolic approximation
- **Simpson 3/8**: Three-eighths rule
- **Romberg Method**: Richardson extrapolation for high precision

### 6. Non-Linear Systems / Sistemas No Lineales
- **Multivariate Newton-Raphson**: For systems of non-linear equations

---

## Installation / Instalación

```bash
# Create virtual environment / Crear entorno virtual
python -m venv .venv

# Activate / Activar
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
source .venv/bin/activate

# Install dependencies / Instalar dependencias
pip install -r requirements.txt
```

Or use the included virtual environment:

```bash
# Activate included venv
.venv\Scripts\activate
```

---

## Running the App / Ejecutar la Aplicación

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

---

## Requirements / Requisitos

```
streamlit>=1.28.0
numpy>=1.24.0
pandas>=2.0.0
sympy>=1.11.0
plotly>=5.15.0
```

---

## How to Use / Cómo Usar

1. **Select a Category** from the sidebar / Selecciona una categoría del menú lateral
2. **Choose a Method** from the dropdown / Elige un método del menú desplegable
3. **Enter Parameters** (function, initial values, tolerance, etc.) / Ingresa parámetros
4. **Click Calculate** to get results / Haz clic en Calcular para obtener resultados
5. **View Results** in the tabs: / Ver resultados en las pestañas:
   - Table / Tabla de datos
   - Error Convergence / Convergencia del error
   - Visualization / Visualización
   - Homework Mode / Modo tarea (step-by-step procedure)

---

## Project Structure / Estructura del Proyecto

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

## Key Features / Características Clave

- **Interactive Matrix Editor**: Editor de matrices interactivo (dimensions 2-10)
- **Real-time Convergence Diagnosis**: Diagnóstico de convergencia en tiempo real (spectral radius)
- **Step-by-Step Procedures**: Procedimientos paso a paso para tareas
- **CSV Export**: Exportación de resultados a CSV
- **Downloadable Procedures**: Procedimientos descargables en texto
- **3D Visualization**: Visualización 3D para sistemas 3x3
- **Error Plots**: Gráficos de convergencia del error
- **LaTeX Formula Display**: Visualización de fórmulas en LaTeX

---

## AcademicUse / Uso Académico

This application is designed to help students understand numerical methods by:

- Providing visual feedback of convergence / Proporcionar retroalimentación visual de la convergencia
- Showing step-by-step procedures / Mostrar procedimientos paso a paso
- Allowing experimentation with parameters / Permitir experimentación con parámetros
- Comparing exact vs. numerical results / Comparar resultados exactos vs numéricos

### Homework Mode / Modo Tarea

Each method includes a "Homework Mode" tab that generates:
- Step-by-step procedure / Procedimiento paso a paso
- Formula derivations / Derivaciones de fórmulas
- Iteration tables / Tablas de iteración
- Error analysis / Análisis de errores

---

## Technical Details / Detalles Técnicos

- **Framework**: Streamlit (web UI)
- **Math Engine**: SymPy (symbolic math), NumPy (numerical)
- **Visualization**: Plotly (interactive charts)
- **Language**: Python 3.9+

### Numerical Methods Implemented:

| Method | Type | Convergence |
|-------|------|-------------|
| Gauss-Seidel | Linear Systems | Linear (if dominant) |
| Richardson | Linear Systems | Depends on ω |
| Newton-Raphson | Roots | Quadratic |
| Secant | Roots | Superlinear (~1.618) |
| Divided Differences | Interpolation | - |
| Trapezoidal | Integration | O(h²) |
| Simpson | Integration | O(h⁴) |
| Romberg | Integration | O(h⁶) or higher |

---

## Author / Autor

**Ivan Acosta Lallemand**  
Universidad de Antioquia  
Faculty of Engineering / Facultad de Ingeniería

---

## License / Licencia

This project is for educational purposes.

---

## Acknowledgments / Agradecimientos

To the professors and classmates of the Numerical Methods course at Universidad de Antioquia for their guidance and feedback.

A los profesores y compañeros del curso de Métodos Numéricos de la Universidad de Antioquia por su guía y retroalimentación.