"""
================================================================================
AI-ASSISTED DEVELOPMENT DOCUMENTATION
================================================================================
AI Tools Used: Google AI Studio (Gemini 1.5 Pro / 2.0)
Key Prompts Given:
  1. "Generate an interactive Streamlit heat transfer analyzer for composite wall conduction and convective boundary conditions."
  2. "Implement dynamic temperature gradient calculations, Plotly profile visualizations, and Pandas summary tables."
  3. "Add robust input validation to catch invalid physical parameters (e.g., negative conductivity, zero thickness, non-physical temperatures) without crashing."
Most Important Manual Fix / Verification:
  - Verified the Fourier 1D conduction resistance network math ($R_{total} = \sum L_i / (k_i \cdot A) + 1/(h_1 A) + 1/(h_2 A)$) and verified that temperature drops across interfaces match steady-state energy conservation.
================================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from io import StringIO
import json

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Heat Transfer Analyser",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Standard Material Thermal Conductivity Presets (W/(m·K)) & Properties
MATERIAL_DATABASE = {
    "Custom Material": {"k": 1.0, "rho": 2000.0, "cp": 1000.0, "category": "Custom"},
    "Copper (Pure)": {"k": 398.0, "rho": 8933.0, "cp": 385.0, "category": "Metal"},
    "Aluminum 6061-T6": {"k": 167.0, "rho": 2700.0, "cp": 896.0, "category": "Metal"},
    "Carbon Steel (1% C)": {"k": 43.0, "rho": 7800.0, "cp": 473.0, "category": "Metal"},
    "Stainless Steel (AISI 304)": {"k": 14.9, "rho": 7900.0, "cp": 477.0, "category": "Metal"},
    "Lead": {"k": 35.3, "rho": 11340.0, "cp": 130.0, "category": "Metal"},
    "Common Brick": {"k": 0.72, "rho": 1920.0, "cp": 835.0, "category": "Building/Masonry"},
    "Concrete (Dense)": {"k": 1.40, "rho": 2300.0, "cp": 880.0, "category": "Building/Masonry"},
    "Fireclay Refractory Brick": {"k": 1.10, "rho": 2050.0, "cp": 960.0, "category": "Refractory"},
    "Window Glass": {"k": 0.96, "rho": 2500.0, "cp": 750.0, "category": "Ceramic/Glass"},
    "Fiberglass Insulation": {"k": 0.038, "rho": 32.0, "cp": 835.0, "category": "Insulation"},
    "Mineral Wool (Rockwool)": {"k": 0.040, "rho": 60.0, "cp": 840.0, "category": "Insulation"},
    "Expanded Polystyrene (EPS)": {"k": 0.033, "rho": 25.0, "cp": 1210.0, "category": "Insulation"},
    "Polyurethane Rigid Foam": {"k": 0.024, "rho": 30.0, "cp": 1400.0, "category": "Insulation"},
    "Silica Aerogel": {"k": 0.014, "rho": 100.0, "cp": 1000.0, "category": "Advanced Insulation"},
    "Wood (Oak, across grain)": {"k": 0.17, "rho": 750.0, "cp": 2380.0, "category": "Organic"},
    "Air (Quiescent at 300K)": {"k": 0.0263, "rho": 1.161, "cp": 1007.0, "category": "Gas"},
}

def inject_custom_css():
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.25rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #475569;
            margin-bottom: 1.5rem;
        }
        .metric-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1rem;
            text-align: center;
        }
        .metric-val {
            font-size: 1.6rem;
            font-weight: 700;
            color: #1e293b;
        }
        .metric-lbl {
            font-size: 0.85rem;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .stAlert {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def validate_positive(val, name="Parameter", allow_zero=False):
    """Validates that a numeric input is positive and physically realistic."""
    if allow_zero:
        if val < 0:
            st.error(f"❌ **Validation Error**: '{name}' cannot be negative ({val}).")
            return False
    else:
        if val <= 0:
            st.error(f"❌ **Validation Error**: '{name}' must be strictly positive ({val} <= 0 is invalid).")
            return False
    return True

def validate_temperature(t_celsius, name="Temperature"):
    """Validates temperature above absolute zero (-273.15 C)."""
    if t_celsius < -273.15:
        st.error(f"❌ **Thermodynamic Error**: '{name}' ({t_celsius} °C) is below Absolute Zero (-273.15 °C).")
        return False
    return True

# ------------------------------------------------------------------------------
# 1. Composite Plane Wall Conduction & Convection Module
# ------------------------------------------------------------------------------
def run_composite_wall_module():
    st.markdown("### 🧱 1D Plane Composite Wall Conduction & Convection")
    st.markdown(
        "Calculate steady-state heat flux $q''$, heat rate $q$, thermal resistance network, "
        "and temperature drops across layered series conductors and fluid convection boundaries."
    )

    col_side, col_main = st.columns([1, 2.2])

    with col_side:
        st.subheader("⚙️ Boundary & System Parameters")
        
        # Cross-sectional Area
        area = st.number_input("Heat Transfer Area $A$ ($m^2$)", min_value=0.001, max_value=1000.0, value=1.0, step=0.1)
        
        # Convection Boundary Conditions
        has_conv_in = st.checkbox("Include Inside Convection ($h_{in}$)", value=True)
        if has_conv_in:
            t_inf_1 = st.number_input("Inside Fluid Temp $T_{\\infty,1}$ (°C)", value=120.0, step=5.0)
            h_1 = st.number_input("Inside Convective Coeff $h_{in}$ ($W/m^2\\cdot K$)", min_value=0.1, max_value=10000.0, value=25.0, step=5.0)
        else:
            t_inf_1 = st.number_input("Inside Surface Temp $T_{s,1}$ (°C)", value=100.0, step=5.0)
            h_1 = None

        has_conv_out = st.checkbox("Include Outside Convection ($h_{out}$)", value=True)
        if has_conv_out:
            t_inf_2 = st.number_input("Outside Fluid Temp $T_{\\infty,2}$ (°C)", value=20.0, step=5.0)
            h_2 = st.number_input("Outside Convective Coeff $h_{out}$ ($W/m^2\\cdot K$)", min_value=0.1, max_value=10000.0, value=10.0, step=2.0)
        else:
            t_inf_2 = st.number_input("Outside Surface Temp $T_{s,2}$ (°C)", value=25.0, step=5.0)
            h_2 = None

        st.markdown("---")
        st.subheader("🧱 Wall Layers Configuration")
        num_layers = st.number_input("Number of Solid Layers", min_value=1, max_value=8, value=3, step=1)

        layers_data = []
        default_materials = ["Common Brick", "Mineral Wool (Rockwool)", "Concrete (Dense)"]
        default_thicknesses = [0.10, 0.05, 0.15]

        for i in range(int(num_layers)):
            with st.expander(f"Layer {i+1} Properties", expanded=(i < 3)):
                mat_preset = st.selectbox(
                    f"Material Preset (Layer {i+1})",
                    list(MATERIAL_DATABASE.keys()),
                    index=list(MATERIAL_DATABASE.keys()).index(default_materials[i % len(default_materials)]) if default_materials[i % len(default_materials)] in MATERIAL_DATABASE else 0,
                    key=f"mat_{i}"
                )
                preset_k = MATERIAL_DATABASE[mat_preset]["k"]
                k_val = st.number_input(
                    f"Thermal Conductivity $k_{i+1}$ ($W/m\\cdot K$)",
                    min_value=0.001,
                    max_value=5000.0,
                    value=float(preset_k),
                    step=0.01,
                    key=f"k_{i}"
                )
                l_val = st.number_input(
                    f"Thickness $L_{i+1}$ ($m$)",
                    min_value=0.0001,
                    max_value=5.0,
                    value=float(default_thicknesses[i % len(default_thicknesses)]) if i < len(default_thicknesses) else 0.05,
                    step=0.01,
                    key=f"l_{i}"
                )
                r_contact = st.number_input(
                    f"Contact Resistance After Layer {i+1} ($K/W$)",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.0,
                    step=0.001,
                    key=f"r_tc_{i}"
                )
                layers_data.append({
                    "layer": i + 1,
                    "material": mat_preset,
                    "k": k_val,
                    "L": l_val,
                    "R_contact": r_contact
                })

    # Calculations & Validations
    with col_main:
        # Check inputs
        if not validate_temperature(t_inf_1, "Inside Temperature") or not validate_temperature(t_inf_2, "Outside Temperature"):
            return
        if not validate_positive(area, "Heat Transfer Area A"):
            return

        # Build Thermal Resistance Network
        r_network = []
        
        # 1. Inside Convection Resistance
        if has_conv_in and h_1:
            r_conv1 = 1.0 / (h_1 * area)
            r_network.append({
                "element": "Inside Convection",
                "type": "Convection",
                "formula": "1 / (h_in * A)",
                "R_value": r_conv1,
                "L": 0.0,
                "k": None
            })
        else:
            r_conv1 = 0.0

        # 2. Conduction Layers & Contact Resistances
        for item in layers_data:
            r_cond = item["L"] / (item["k"] * area)
            r_network.append({
                "element": f"Layer {item['layer']} ({item['material']})",
                "type": "Conduction",
                "formula": "L / (k * A)",
                "R_value": r_cond,
                "L": item["L"],
                "k": item["k"]
            })
            if item["R_contact"] > 0:
                r_network.append({
                    "element": f"Interface Contact {item['layer']}-{item['layer']+1}",
                    "type": "Contact Resistance",
                    "formula": "R_tc",
                    "R_value": item["R_contact"],
                    "L": 0.0,
                    "k": None
                })

        # 3. Outside Convection Resistance
        if has_conv_out and h_2:
            r_conv2 = 1.0 / (h_2 * area)
            r_network.append({
                "element": "Outside Convection",
                "type": "Convection",
                "formula": "1 / (h_out * A)",
                "R_value": r_conv2,
                "L": 0.0,
                "k": None
            })
        else:
            r_conv2 = 0.0

        r_total = sum(el["R_value"] for el in r_network)
        delta_t_overall = t_inf_1 - t_inf_2
        
        if r_total <= 0:
            st.error("Total thermal resistance cannot be zero.")
            return

        # Heat transfer rate Q and heat flux q"
        heat_rate_q = delta_t_overall / r_total
        heat_flux = heat_rate_q / area
        overall_u = 1.0 / (r_total * area)  # W/(m2.K)

        # Interface Temperature Profiles
        curr_t = t_inf_1
        x_coords = [0.0]
        t_coords = [curr_t]
        layer_bounds = [0.0]
        temp_interfaces = [curr_t]
        
        current_x = 0.0
        
        # Convection step 1
        if has_conv_in:
            drop_conv1 = heat_rate_q * r_conv1
            curr_t -= drop_conv1
            # Convective boundary layer offset in x for visualization
            x_coords = [-0.015, 0.0]
            t_coords = [t_inf_1, curr_t]
            temp_interfaces = [t_inf_1, curr_t]

        for item in layers_data:
            r_cond = item["L"] / (item["k"] * area)
            drop_cond = heat_rate_q * r_cond
            curr_t -= drop_cond
            current_x += item["L"]
            x_coords.append(current_x)
            t_coords.append(curr_t)
            layer_bounds.append(current_x)
            temp_interfaces.append(curr_t)

            if item["R_contact"] > 0:
                drop_contact = heat_rate_q * item["R_contact"]
                curr_t -= drop_contact
                x_coords.append(current_x)
                t_coords.append(curr_t)

        if has_conv_out:
            drop_conv2 = heat_rate_q * r_conv2
            curr_t -= drop_conv2
            x_coords.append(current_x + 0.015)
            t_coords.append(curr_t)
            temp_interfaces.append(curr_t)

        # Key Result Metrics Cards
        st.subheader("📊 Key Thermal Results")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Heat Rate ($Q$)", f"{heat_rate_q:.2f} W")
        with m2:
            st.metric("Heat Flux ($q''$)", f"{heat_flux:.2f} W/m²")
        with m3:
            st.metric("Total Resistance ($R_{th}$)", f"{r_total:.4f} K/W")
        with m4:
            st.metric("Overall U-Value ($U$)", f"{overall_u:.3f} W/m²·K")

        # Visual Temperature Gradient Chart
        st.subheader("📈 Steady-State Temperature Profile $T(x)$")
        
        fig = go.Figure()

        # Add Layer Background Shading
        prev_x = 0.0
        colors = ["#e2e8f0", "#fed7aa", "#bbf7d0", "#bfdbfe", "#fef08a", "#ddd6fe", "#fbcfe8", "#cbd5e1"]
        for idx, item in enumerate(layers_data):
            next_x = prev_x + item["L"]
            fig.add_vrect(
                x0=prev_x,
                x1=next_x,
                fillcolor=colors[idx % len(colors)],
                opacity=0.45,
                layer="below",
                line_width=1,
                line_color="#94a3b8",
                annotation_text=f"L{idx+1}: {item['material'][:14]} (k={item['k']})",
                annotation_position="top left",
            )
            prev_x = next_x

        # Temperature Curve Line
        fig.add_trace(
            go.Scatter(
                x=x_coords,
                y=t_coords,
                mode="lines+markers+text",
                name="Temperature T(x)",
                line=dict(color="#ef4444", width=3.5),
                marker=dict(size=8, color="#991b1b", symbol="circle"),
                text=[f"{t:.1f}°C" for t in t_coords],
                textposition="top center",
                hovertemplate="<b>Position x</b>: %{x:.4f} m<br><b>Temp T</b>: %{y:.2f} °C<extra></extra>",
            )
        )

        fig.update_layout(
            title="1D Conduction & Convection Temperature Gradient Across Composite Wall",
            xaxis_title="Wall Thickness Coordinate x (m)",
            yaxis_title="Temperature T (°C)",
            hovermode="closest",
            template="plotly_white",
            margin=dict(l=40, r=40, t=50, b=40),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Thermal Resistance Network Table Breakdown
        st.subheader("📋 Thermal Resistance Breakdown Table")
        
        df_network = pd.DataFrame([
            {
                "Network Element": el["element"],
                "Mechanism": el["type"],
                "Formula": el["formula"],
                "Resistance R (K/W)": round(el["R_value"], 5),
                "% of Total Resistance": f"{(el['R_value'] / r_total) * 100:.1f} %",
                "Temperature Drop ΔT (K)": round(heat_rate_q * el["R_value"], 2)
            }
            for el in r_network
        ])
        st.dataframe(df_network, use_container_width=True, hide_index=True)

        # Export Options
        st.markdown("#### 💾 Export Calculated Results")
        csv_buffer = StringIO()
        df_network.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Resistance Table (CSV)",
            data=csv_buffer.getvalue(),
            file_name="composite_wall_thermal_analysis.csv",
            mime="text/csv"
        )


# ------------------------------------------------------------------------------
# 2. Radial Conduction & Critical Insulation Thickness Module
# ------------------------------------------------------------------------------
def run_radial_conduction_module():
    st.markdown("### 🔘 Radial Conduction (Pipes & Cylinders) & Critical Radius of Insulation")
    st.markdown(
        "Simulate heat loss from insulated pipes/cylinders and compute the **critical radius of insulation** ($r_{cr} = k/h_o$). "
        "Adding insulation when $r_{outer} < r_{cr}$ increases heat loss until reaching the maximum peak!"
    )

    col_side, col_main = st.columns([1, 2.2])

    with col_side:
        st.subheader("⚙️ Pipe & Insulation Geometry")
        geometry_type = st.radio("Geometry Configuration", ["Cylinder / Pipe", "Sphere / Vessel"])
        
        length = 1.0
        if geometry_type == "Cylinder / Pipe":
            length = st.number_input("Cylinder/Pipe Length $L$ ($m$)", min_value=0.01, max_value=500.0, value=5.0, step=0.5)

        r_inner = st.number_input("Inner Radius $r_1$ ($m$)", min_value=0.001, max_value=5.0, value=0.05, step=0.005, format="%.3f")
        r_pipe_outer = st.number_input("Pipe Wall Outer Radius $r_2$ ($m$)", min_value=0.002, max_value=5.5, value=0.055, step=0.005, format="%.3f")
        
        if r_pipe_outer <= r_inner:
            st.error("Pipe outer radius $r_2$ must be greater than inner radius $r_1$.")
            return

        pipe_mat = st.selectbox("Pipe Material", ["Carbon Steel (1% C)", "Copper (Pure)", "Stainless Steel (AISI 304)", "Concrete (Dense)"])
        k_pipe = MATERIAL_DATABASE[pipe_mat]["k"]

        ins_mat = st.selectbox("Insulation Material", ["Fiberglass Insulation", "Mineral Wool (Rockwool)", "Polyurethane Rigid Foam", "Silica Aerogel", "Expanded Polystyrene (EPS)"])
        k_ins = MATERIAL_DATABASE[ins_mat]["k"]

        ins_thickness = st.slider("Insulation Layer Thickness ($m$)", min_value=0.0, max_value=0.30, value=0.04, step=0.002, format="%.3f")
        r_outer_total = r_pipe_outer + ins_thickness

        st.markdown("---")
        st.subheader("🌡️ Fluid & Convective Conditions")
        t_inner_fluid = st.number_input("Internal Fluid Temp $T_{\\infty,i}$ (°C)", value=220.0, step=5.0)
        h_inner = st.number_input("Internal Convection Coeff $h_i$ ($W/m^2\\cdot K$)", min_value=1.0, max_value=5000.0, value=200.0, step=10.0)

        t_ambient = st.number_input("Ambient Ambient Temp $T_{\\infty,o}$ (°C)", value=25.0, step=2.0)
        h_outer = st.number_input("Outer Convection Coeff $h_o$ ($W/m^2\\cdot K$)", min_value=0.5, max_value=500.0, value=12.0, step=1.0)

    with col_main:
        # Critical Radius Formula
        if geometry_type == "Cylinder / Pipe":
            r_cr = k_ins / h_outer
            r_cr_formula = "k_{ins} / h_o"
        else:
            r_cr = (2.0 * k_ins) / h_outer
            r_cr_formula = "2 k_{ins} / h_o"

        # Resistance calculations for current point
        if geometry_type == "Cylinder / Pipe":
            area_in = 2.0 * np.pi * r_inner * length
            area_out = 2.0 * np.pi * r_outer_total * length
            
            r_conv_i = 1.0 / (h_inner * area_in)
            r_cond_pipe = np.log(r_pipe_outer / r_inner) / (2.0 * np.pi * k_pipe * length)
            r_cond_ins = (np.log(r_outer_total / r_pipe_outer) / (2.0 * np.pi * k_ins * length)) if ins_thickness > 0 else 0.0
            r_conv_o = 1.0 / (h_outer * area_out)
        else:
            area_in = 4.0 * np.pi * (r_inner ** 2)
            area_out = 4.0 * np.pi * (r_outer_total ** 2)
            
            r_conv_i = 1.0 / (h_inner * area_in)
            r_cond_pipe = (1.0 / r_inner - 1.0 / r_pipe_outer) / (4.0 * np.pi * k_pipe)
            r_cond_ins = ((1.0 / r_pipe_outer - 1.0 / r_outer_total) / (4.0 * np.pi * k_ins)) if ins_thickness > 0 else 0.0
            r_conv_o = 1.0 / (h_outer * area_out)

        r_tot = r_conv_i + r_cond_pipe + r_cond_ins + r_conv_o
        q_current = (t_inner_fluid - t_ambient) / r_tot

        # Display Metrics
        st.subheader("📊 Radial Thermal Metrics")
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            st.metric("Critical Radius $r_{cr}$", f"{r_cr * 1000.0:.2f} mm")
        with rc2:
            st.metric("Heat Loss Rate ($Q$)", f"{q_current:.2f} W")
        with rc3:
            st.metric("Total Resistance $R_{th}$", f"{r_tot:.4f} K/W")
        with rc4:
            pipe_outer_mm = r_pipe_outer * 1000.0
            if r_pipe_outer < r_cr:
                st.warning(f"⚠️ $r_2$ ({pipe_outer_mm:.1f}mm) < $r_{cr}$ ({r_cr*1000:.1f}mm): Thin insulation increases heat loss!")
            else:
                st.success(f"✅ $r_2$ ({pipe_outer_mm:.1f}mm) > $r_{cr}$: Any added insulation reduces heat loss.")

        # Critical Radius Heat Loss vs Outer Radius Simulation Curve
        st.subheader("📈 Heat Loss $Q$ vs. Outer Radius $r_o$ (Critical Radius Effect)")
        
        r_sweep = np.linspace(r_pipe_outer, max(r_pipe_outer + 0.15, r_cr * 2.5), 150)
        q_sweep = []
        r_tot_sweep = []

        for r_val in r_sweep:
            if geometry_type == "Cylinder / Pipe":
                a_o = 2.0 * np.pi * r_val * length
                r_ins_sweep = np.log(r_val / r_pipe_outer) / (2.0 * np.pi * k_ins * length)
                r_o_sweep = 1.0 / (h_outer * a_o)
            else:
                a_o = 4.0 * np.pi * (r_val ** 2)
                r_ins_sweep = (1.0 / r_pipe_outer - 1.0 / r_val) / (4.0 * np.pi * k_ins)
                r_o_sweep = 1.0 / (h_outer * a_o)
                
            r_tot_s = r_conv_i + r_cond_pipe + r_ins_sweep + r_o_sweep
            q_s = (t_inner_fluid - t_ambient) / r_tot_s
            q_sweep.append(q_s)
            r_tot_sweep.append(r_tot_s)

        fig_rad = go.Figure()
        fig_rad.add_trace(
            go.Scatter(
                x=r_sweep * 1000.0,
                y=q_sweep,
                mode="lines",
                name="Heat Loss Q(r_o)",
                line=dict(color="#2563eb", width=3.5),
                hovertemplate="Outer Radius: %{x:.1f} mm<br>Heat Loss: %{y:.2f} W<extra></extra>",
            )
        )

        # Highlight Critical Radius
        fig_rad.add_vline(
            x=r_cr * 1000.0,
            line_dash="dash",
            line_color="#dc2626",
            line_width=2,
            annotation_text=f"Critical Radius r_cr = {r_cr*1000:.1f} mm",
            annotation_position="top right"
        )

        # Highlight Current Operating Point
        fig_rad.add_trace(
            go.Scatter(
                x=[r_outer_total * 1000.0],
                y=[q_current],
                mode="markers",
                marker=dict(color="#16a34a", size=12, symbol="diamond"),
                name="Current Operating Point",
                hovertemplate="Current r_o: %{x:.1f} mm<br>Current Q: %{y:.2f} W<extra></extra>",
            )
        )

        fig_rad.update_layout(
            title=f"Heat Transfer Rate vs. Outer Radius for Insulated {geometry_type}",
            xaxis_title="Outer Radius r_o (mm)",
            yaxis_title="Heat Transfer Rate Q (W)",
            template="plotly_white",
            height=420,
        )
        st.plotly_chart(fig_rad, use_container_width=True)


# ------------------------------------------------------------------------------
# 3. Extended Surfaces / Fin Heat Transfer Module
# ------------------------------------------------------------------------------
def run_fin_module():
    st.markdown("### 🪮 Extended Surfaces (Fin Heat Transfer & Efficiency)")
    st.markdown(
        "Evaluate straight rectangular, pin, and annular fins. Compute **fin parameter** $m = \\sqrt{hP/(kA_c)}$, "
        "**fin efficiency** $\\eta_f$, **fin effectiveness** $\\epsilon_f$, and temperature distribution $\\theta(x)/\\theta_b$."
    )

    col_side, col_main = st.columns([1, 2.2])

    with col_side:
        st.subheader("⚙️ Fin Geometry & Type")
        fin_profile = st.selectbox("Fin Type", ["Straight Rectangular Fin", "Pin Fin (Cylindrical)", "Annular (Radial) Fin"])
        tip_condition = st.selectbox("Tip Boundary Condition", ["Convective Tip (Real)", "Adiabatic / Insulated Tip", "Infinitely Long Fin ($L \\to \\infty$)"])

        mat_fin = st.selectbox("Fin Material", ["Aluminum 6061-T6", "Copper (Pure)", "Carbon Steel (1% C)", "Stainless Steel (AISI 304)"])
        k_fin = MATERIAL_DATABASE[mat_fin]["k"]

        fin_length = st.number_input("Fin Length $L$ ($m$)", min_value=0.002, max_value=1.0, value=0.06, step=0.005)
        
        if fin_profile == "Straight Rectangular Fin":
            fin_width = st.number_input("Fin Width $w$ ($m$)", min_value=0.005, max_value=2.0, value=0.20, step=0.01)
            fin_thick = st.number_input("Fin Thickness $t$ ($m$)", min_value=0.0005, max_value=0.1, value=0.003, step=0.0005)
            p_perimeter = 2.0 * (fin_width + fin_thick)
            a_cross = fin_width * fin_thick
            a_surface = 2.0 * fin_width * fin_length + 2.0 * fin_thick * fin_length
        elif fin_profile == "Pin Fin (Cylindrical)":
            pin_dia = st.number_input("Pin Diameter $D$ ($m$)", min_value=0.001, max_value=0.1, value=0.008, step=0.001)
            p_perimeter = np.pi * pin_dia
            a_cross = (np.pi / 4.0) * (pin_dia ** 2)
            a_surface = np.pi * pin_dia * fin_length
        else: # Annular Fin
            r_1 = st.number_input("Base Pipe Radius $r_1$ ($m$)", min_value=0.005, max_value=0.5, value=0.025, step=0.005)
            r_2 = st.number_input("Outer Fin Radius $r_2$ ($m$)", min_value=r_1 + 0.002, max_value=1.0, value=0.055, step=0.005)
            fin_thick = st.number_input("Fin Thickness $t$ ($m$)", min_value=0.0005, max_value=0.05, value=0.002, step=0.0005)
            p_perimeter = 2.0 * np.pi * (r_1 + r_2)
            a_cross = 2.0 * np.pi * r_1 * fin_thick
            fin_length = r_2 - r_1
            a_surface = 2.0 * np.pi * (r_2**2 - r_1**2) + 2.0 * np.pi * r_2 * fin_thick

        st.markdown("---")
        st.subheader("🌡️ Thermal Conditions")
        t_base = st.number_input("Base Temperature $T_b$ (°C)", value=140.0, step=5.0)
        t_amb = st.number_input("Ambient Fluid Temp $T_\\infty$ (°C)", value=25.0, step=2.0)
        h_fin = st.number_input("Convection Heat Transfer Coeff $h$ ($W/m^2\\cdot K$)", min_value=1.0, max_value=1000.0, value=35.0, step=5.0)

    with col_main:
        theta_b = t_base - t_amb
        m_param = np.sqrt((h_fin * p_perimeter) / (k_fin * a_cross))
        M_param = np.sqrt(h_fin * p_perimeter * k_fin * a_cross) * theta_b
        
        # Calculate Heat Rate q_f and Efficiency
        if tip_condition == "Adiabatic / Insulated Tip":
            q_fin = M_param * np.tanh(m_param * fin_length)
            eta_fin = np.tanh(m_param * fin_length) / (m_param * fin_length)
        elif tip_condition == "Infinitely Long Fin ($L \\to \\infty$)":
            q_fin = M_param
            eta_fin = 1.0 / (m_param * fin_length)
        else: # Convective Tip
            h_over_mk = h_fin / (m_param * k_fin)
            sinh_mL = np.sinh(m_param * fin_length)
            cosh_mL = np.cosh(m_param * fin_length)
            num = sinh_mL + h_over_mk * cosh_mL
            den = cosh_mL + h_over_mk * sinh_mL
            q_fin = M_param * (num / den)
            # Corrected length approach for efficiency
            l_c = fin_length + (a_cross / p_perimeter)
            eta_fin = np.tanh(m_param * l_c) / (m_param * l_c)

        # Base heat transfer without fin (over base contact area)
        q_no_fin = h_fin * a_cross * theta_b
        effectiveness = q_fin / q_no_fin if q_no_fin > 0 else 0.0

        st.subheader("📊 Fin Performance Summary")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.metric("Fin Heat Rate ($q_f$)", f"{q_fin:.2f} W")
        with f2:
            st.metric("Fin Efficiency ($\\eta_f$)", f"{eta_fin * 100.0:.1f} %")
        with f3:
            st.metric("Fin Effectiveness ($\\epsilon_f$)", f"{effectiveness:.2f}x")
        with f4:
            st.metric("Fin Parameter ($m$)", f"{m_param:.2f} m⁻¹")

        if effectiveness < 2.0:
            st.warning("⚠️ Fin effectiveness $\\epsilon_f < 2.0$: Using fins in this configuration may not be economically justified.")
        else:
            st.success("✅ Fin effectiveness $\\epsilon_f > 2.0$: High thermal enhancement justified!")

        # Temperature distribution along fin length
        x_fin = np.linspace(0, fin_length, 100)
        if tip_condition == "Adiabatic / Insulated Tip":
            theta_ratio = np.cosh(m_param * (fin_length - x_fin)) / np.cosh(m_param * fin_length)
        elif tip_condition == "Infinitely Long Fin ($L \\to \\infty$)":
            theta_ratio = np.exp(-m_param * x_fin)
        else: # Convective Tip
            h_mk = h_fin / (m_param * k_fin)
            theta_ratio = (np.cosh(m_param * (fin_length - x_fin)) + h_mk * np.sinh(m_param * (fin_length - x_fin))) / (np.cosh(m_param * fin_length) + h_mk * np.sinh(m_param * fin_length))

        t_fin_profile = t_amb + theta_b * theta_ratio

        fig_fin = go.Figure()
        fig_fin.add_trace(
            go.Scatter(
                x=x_fin * 1000.0,
                y=t_fin_profile,
                mode="lines",
                line=dict(color="#f97316", width=3.5),
                name="Fin Temperature T(x)",
                hovertemplate="Position x: %{x:.1f} mm<br>Temperature: %{y:.2f} °C<extra></extra>",
            )
        )
        fig_fin.update_layout(
            title=f"Temperature Distribution along {fin_profile}",
            xaxis_title="Distance from Base x (mm)",
            yaxis_title="Temperature T (°C)",
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_fin, use_container_width=True)


# ------------------------------------------------------------------------------
# 4. Transient Conduction & Lumped Capacitance Module
# ------------------------------------------------------------------------------
def run_transient_module():
    st.markdown("### ⏱️ Transient Conduction (Lumped Capacitance Method)")
    st.markdown(
        "Model unsteady cooling/heating of solids using the Lumped Capacitance Model. "
        "Evaluates the **Biot number** ($Bi = h L_c / k$). For validity, $Bi < 0.1$ is required for spatially uniform temperature."
    )

    col_side, col_main = st.columns([1, 2.2])

    with col_side:
        st.subheader("⚙️ Body Geometry & Material")
        geom = st.selectbox("Body Geometry", ["Sphere", "Long Cylinder", "Flat Plate (2-sided cooling)", "General Custom Solid"])

        mat_preset = st.selectbox("Solid Material", list(MATERIAL_DATABASE.keys()), index=1)
        k_val = MATERIAL_DATABASE[mat_preset]["k"]
        rho_val = MATERIAL_DATABASE[mat_preset]["rho"]
        cp_val = MATERIAL_DATABASE[mat_preset]["cp"]

        if geom == "Sphere":
            radius = st.number_input("Sphere Radius $r$ ($m$)", min_value=0.001, max_value=1.0, value=0.025, step=0.005)
            volume = (4.0 / 3.0) * np.pi * (radius ** 3)
            area_s = 4.0 * np.pi * (radius ** 2)
            l_c = radius / 3.0
        elif geom == "Long Cylinder":
            radius = st.number_input("Cylinder Radius $r$ ($m$)", min_value=0.001, max_value=1.0, value=0.025, step=0.005)
            l_cyl = st.number_input("Cylinder Length $L$ ($m$)", min_value=0.05, max_value=5.0, value=1.0, step=0.1)
            volume = np.pi * (radius ** 2) * l_cyl
            area_s = 2.0 * np.pi * radius * l_cyl
            l_c = radius / 2.0
        elif geom == "Flat Plate (2-sided cooling)":
            thickness = st.number_input("Total Thickness $2L$ ($m$)", min_value=0.001, max_value=0.5, value=0.02, step=0.002)
            width = st.number_input("Plate Width ($m$)", min_value=0.05, max_value=2.0, value=0.5, step=0.05)
            height = st.number_input("Plate Height ($m$)", min_value=0.05, max_value=2.0, value=0.5, step=0.05)
            volume = thickness * width * height
            area_s = 2.0 * width * height
            l_c = thickness / 2.0
        else:
            volume = st.number_input("Volume $V$ ($m^3$)", min_value=1e-6, max_value=10.0, value=0.001, step=0.0001, format="%.5f")
            area_s = st.number_input("Surface Area $A_s$ ($m^2$)", min_value=1e-4, max_value=50.0, value=0.06, step=0.005)
            l_c = volume / area_s

        st.markdown("---")
        st.subheader("🌡️ Initial & Ambient Conditions")
        t_init = st.number_input("Initial Uniform Temp $T_i$ (°C)", value=350.0, step=10.0)
        t_env = st.number_input("Ambient Fluid Temp $T_\\infty$ (°C)", value=25.0, step=2.0)
        h_conv = st.number_input("Convection Coeff $h$ ($W/m^2\\cdot K$)", min_value=1.0, max_value=5000.0, value=80.0, step=10.0)
        sim_time = st.number_input("Simulation Duration (seconds)", min_value=10, max_value=7200, value=600, step=30)

    with col_main:
        biot_number = (h_conv * l_c) / k_val
        thermal_diffusivity_alpha = k_val / (rho_val * cp_val)
        thermal_time_constant_tau = (rho_val * volume * cp_val) / (h_conv * area_s)
        total_energy_transfer_max = rho_val * volume * cp_val * (t_init - t_env)

        st.subheader("📊 Lumped Parameter Assessment")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.metric("Biot Number ($Bi$)", f"{biot_number:.4f}")
        with b2:
            st.metric("Time Constant ($\\tau$)", f"{thermal_time_constant_tau:.1f} s")
        with b3:
            st.metric("Char. Length ($L_c$)", f"{l_c * 1000.0:.2f} mm")
        with b4:
            st.metric("Thermal Diffusivity ($\\alpha$)", f"{thermal_diffusivity_alpha*1e6:.2f} mm²/s")

        if biot_number < 0.1:
            st.success("✅ **Biot number $Bi < 0.1$**: Lumped capacitance assumption is mathematically valid ($< 5\\%$ spatial error).")
        else:
            st.error(f"❌ **Biot number $Bi = {biot_number:.3f} > 0.1$**: Internal conduction resistance is significant! Lumped capacitance introduces spatial gradient errors. Multi-term or Heisler charts recommended.")

        # Time transient curve
        t_array = np.linspace(0, sim_time, 200)
        temp_curve = t_env + (t_init - t_env) * np.exp(-t_array / thermal_time_constant_tau)
        heat_cumulative = total_energy_transfer_max * (1.0 - np.exp(-t_array / thermal_time_constant_tau))

        fig_trans = go.Figure()
        fig_trans.add_trace(
            go.Scatter(
                x=t_array,
                y=temp_curve,
                mode="lines",
                name="Temperature T(t)",
                line=dict(color="#0284c7", width=3.5),
                hovertemplate="Time: %{x:.1f} s<br>Temp: %{y:.2f} °C<extra></extra>",
            )
        )
        fig_trans.add_hline(y=t_env, line_dash="dash", line_color="#64748b", annotation_text=f"Ambient T_inf = {t_env}°C")
        
        # Add 1-tau, 2-tau, 3-tau markers
        for tau_mult in [1, 2, 3]:
            tau_t = tau_mult * thermal_time_constant_tau
            if tau_t <= sim_time:
                tau_temp = t_env + (t_init - t_env) * np.exp(-tau_mult)
                fig_trans.add_trace(
                    go.Scatter(
                        x=[tau_t],
                        y=[tau_temp],
                        mode="markers+text",
                        name=f"{tau_mult}τ ({(1-np.exp(-tau_mult))*100:.1f}% changed)",
                        marker=dict(size=9),
                        text=[f"{tau_mult}τ ({tau_temp:.1f}°C)"],
                        textposition="top right",
                    )
                )

        fig_trans.update_layout(
            title="Transient Cooling / Heating Response T(t)",
            xaxis_title="Elapsed Time t (seconds)",
            yaxis_title="Body Temperature T (°C)",
            template="plotly_white",
            height=420,
        )
        st.plotly_chart(fig_trans, use_container_width=True)


# ------------------------------------------------------------------------------
# Main Application Flow & Sidebar Navigation
# ------------------------------------------------------------------------------
def main():
    inject_custom_css()

    st.markdown('<div class="main-header">🔥 Heat Transfer Analyser</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Production-grade Thermal Engineering simulation workbench for Composite Walls, Radial Systems, Extended Surfaces (Fins), and Transient Conduction.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Navigation")
        app_mode = st.radio(
            "Select Thermal Module:",
            [
                "🧱 1D Composite Wall Conduction",
                "🔘 Radial Conduction & Critical Radius",
                "🪮 Extended Surfaces (Fins)",
                "⏱️ Transient Conduction (Lumped)",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown("### 📚 Engineering Reference")
        st.info(
            """
            **Governing Equations**:
            - **Fourier's Conduction**:
              $q = -k A \\frac{dT}{dx}$
            - **Newton's Convection**:
              $q = h A (T_s - T_\\infty)$
            - **Thermal Resistance Network**:
              $R_{tot} = \\sum R_{cond} + \\sum R_{conv}$
            - **Critical Radius**:
              $r_{cr} = \\frac{k}{h_o}$
            - **Fin Parameter**:
              $m = \\sqrt{\\frac{h P}{k A_c}}$
            - **Biot Number**:
              $Bi = \\frac{h L_c}{k}$
            """
        )

    if app_mode == "🧱 1D Composite Wall Conduction":
        run_composite_wall_module()
    elif app_mode == "🔘 Radial Conduction & Critical Radius":
        run_radial_conduction_module()
    elif app_mode == "🪮 Extended Surfaces (Fins)":
        run_fin_module()
    elif app_mode == "⏱️ Transient Conduction (Lumped)":
        run_transient_module()


if __name__ == "__main__":
    main()
