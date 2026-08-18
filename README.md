# 🔥 Heat Transfer Analyser (Streamlit & Thermal Engineering Workbench)

## 🚀 Live App
[Click here to view the live Heat Transfer Analyser](https://heat-exchanger-hammink.streamlit.app/)
An academic-grade, production-ready interactive Heat Transfer Simulation Application built for mechanical, chemical, and thermal systems engineers.

---

## 🌟 Overview & Features

1. **🧱 1D Composite Plane Wall Conduction & Convection**
   - Multi-layer series conduction with custom materials or presets.
   - Internal and external fluid convection boundary conditions ($h_{in}, h_{out}$).
   - Contact resistances ($R_{tc}$) at material interfaces.
   - Dynamic temperature gradient profile $T(x)$ with Plotly interactive visualization and layer shading.
   - Full thermal resistance network table ($R_i$, % contribution, and interface temperature drops).
   - Export analysis to CSV.

2. **🔘 Radial Conduction (Pipes & Cylinders) & Critical Radius of Insulation**
   - Cylindrical pipe and spherical vessel heat loss simulations.
   - Analytical computation of **Critical Radius of Insulation** ($r_{cr} = k/h_o$ for cylinders, $r_{cr} = 2k/h_o$ for spheres).
   - Continuous curve plotting $Q$ vs. outer radius $r_o$ demonstrating the peak heat loss phenomenon.
   - Visual warning indicator for thin insulation regime ($r < r_{cr}$).

3. **🪮 Extended Surfaces (Fin Heat Transfer & Efficiency)**
   - Straight rectangular fins, pin fins (cylindrical), and annular radial fins.
   - Three boundary conditions: Convective tip, Insulated (adiabatic) tip, and Infinitely long fin.
   - Computation of fin parameter $m$, base heat rate $q_f$, fin efficiency $\eta_f$, and fin effectiveness $\epsilon_f$.
   - 1D temperature distribution curve along the fin length $\theta(x)/\theta_b$.

4. **⏱️ Transient Conduction (Lumped Capacitance Method)**
   - Validation of the **Biot number** ($Bi = h L_c / k < 0.1$) with automated warning for thermal gradient errors.
   - Sphere, long cylinder, flat plate, and custom 3D geometries.
   - Exponential cooling/heating temperature curves $T(t)$, time constants $\tau$, and cumulative energy transfer $Q(t)$.

5. **🛡️ Robust Input Validation & Thermodynamic Guardrails**
   - Validates positive thermal conductivities ($k > 0$).
   - Validates positive thicknesses, radii, and convection coefficients ($h > 0, L > 0$).
   - Absolute zero temperature safety checks ($T \ge -273.15^\circ\text{C}$).
   - Error prevention for inverted radii ($r_{outer} > r_{inner}$).

---

## 🚀 Quick Start & Installation

### Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12
- pip package manager

### 1. Clone or Download the Project
```bash
git clone <repository_url>
cd heat-transfer-analyser
```

### 2. Create and Activate a Virtual Environment
```bash
# On macOS / Linux:
python3 -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
venv\Scripts\activate
```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
The application will open in your browser at `http://localhost:8501`.

---

## 🧮 Governing Equations & Mathematical Formulations

### 1. Composite Wall Fourier Resistance Network
$$q = \frac{T_{\infty,1} - T_{\infty,2}}{R_{total}}$$
$$R_{total} = \frac{1}{h_1 A} + \sum_{i=1}^{N} \frac{L_i}{k_i A} + \sum R_{tc} + \frac{1}{h_2 A}$$

### 2. Cylindrical Radial Conduction
$$R_{cyl} = \frac{\ln(r_{i+1}/r_i)}{2 \pi k L}, \quad r_{cr} = \frac{k_{ins}}{h_o}$$

### 3. Fin Heat Transfer Parameter & Efficiency
$$m = \sqrt{\frac{h P}{k A_c}}$$
$$\eta_{fin, adiabatic} = \frac{\tanh(m L)}{m L}, \quad q_f = \sqrt{h P k A_c} \, \theta_b \tanh(m L)$$

### 4. Lumped Capacitance Transient
$$Bi = \frac{h L_c}{k}, \quad L_c = \frac{V}{A_s}$$
$$\frac{T(t) - T_\infty}{T_i - T_\infty} = \exp\left(-\frac{t}{\tau}\right), \quad \tau = \frac{\rho V c_p}{h A_s}$$

---

## 📄 License & Attribution
Developed with AI-assisted engineering methodology in Google AI Studio. Verified for steady-state energy conservation and thermodynamic first-principles accuracy.
