import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from engine import (
    calculate_decision_tree,
    calculate_ahp,
    calculate_topsis,
)
from sync_helpers import sync_rename_alternatives

st.set_page_config(
    page_title="Dynamic DSS Platform | PayFlow Case Study",
    page_icon="📊",
    layout="wide",
)


# ==============================================================================
# PRESET CONFIGURATIONS (DEFAULT = PAYFLOW)
# ==============================================================================
def load_preset(preset_name: str):
    if preset_name == "PayFlow (Default Project Case)":
        st.session_state.company_name = "PayFlow"
        st.session_state.problem_statement = (
            "Select one cloud hosting architecture from three candidates to handle peak payday "
            "and holiday traffic surges while minimizing total cost, reducing latency, and enforcing strict financial data security."
        )
        st.session_state.currency_unit = "$M"
        st.session_state.sync_alts = True
        st.session_state.include_do_nothing = True
        st.session_state.do_nothing_payoff = 0.0

        st.session_state.dt_alternatives = [
            "Dedicated Data Center",
            "Hybrid Cloud (AWS + Edge)",
            "Managed Private Cloud",
        ]
        st.session_state.dt_scenarios = ["High Surge", "Normal Traffic"]
        st.session_state.dt_probabilities = np.array([
            [0.65, 0.35],
            [0.65, 0.35],
            [0.65, 0.35],
        ], dtype=float)
        st.session_state.dt_option_costs = [14.0, 9.0, 6.0]
        st.session_state.dt_payoffs = np.array([
            [40.0, 22.0],
            [30.0, 23.0],
            [21.0, 20.0],
        ], dtype=float)

        st.session_state.mcda_alternatives = [
            "Dedicated Data Center",
            "Hybrid Cloud (AWS + Edge)",
            "Managed Private Cloud",
        ]
        st.session_state.criteria = [
            "Total Cost ($M)",
            "Latency (ms)",
            "Security (1-10)",
            "Scalability (1-10)",
        ]
        st.session_state.criteria_types = ["Cost", "Cost", "Benefit", "Benefit"]
        st.session_state.ahp_matrix = np.array([
            [1.0,   2.0,   3.0,   4.0],
            [0.5,   1.0,   2.0,   3.0],
            [1/3.0, 0.5,   1.0,   2.0],
            [0.25,  1/3.0, 0.5,   1.0],
        ], dtype=float)
        st.session_state.topsis_matrix = np.array([
            [14.0, 12.0, 9.0, 6.0],
            [9.0,  22.0, 8.0, 9.0],
            [6.0,  28.0, 8.0, 7.0],
        ], dtype=float)

    elif preset_name == "Nada's Bakery (Option-Specific Probs)":
        st.session_state.company_name = "Nada's Bakery Chain"
        st.session_state.problem_statement = (
            "Decide whether to open a new branch, launch an online delivery service, "
            "or do nothing given different sales probabilities for each option."
        )
        st.session_state.currency_unit = "£"
        st.session_state.sync_alts = True
        st.session_state.include_do_nothing = True
        st.session_state.do_nothing_payoff = 0.0

        st.session_state.dt_alternatives = [
            "Open a new branch",
            "Launch an online delivery service",
        ]
        st.session_state.dt_scenarios = ["High Sales", "Low Sales"]
        st.session_state.dt_probabilities = np.array([
            [0.70, 0.30],
            [0.50, 0.50],
        ], dtype=float)
        st.session_state.dt_option_costs = [400000.0, 250000.0]
        st.session_state.dt_payoffs = np.array([
            [950000.0, 500000.0],
            [800000.0, 400000.0],
        ], dtype=float)

        st.session_state.mcda_alternatives = [
            "Open a new branch",
            "Launch an online delivery service",
        ]
        st.session_state.criteria = ["Cost (£)", "High Sales Potential", "Low Sales Safety"]
        st.session_state.criteria_types = ["Cost", "Benefit", "Benefit"]
        st.session_state.ahp_matrix = np.ones((3, 3), dtype=float)
        st.session_state.topsis_matrix = np.array([
            [400000.0, 950000.0, 500000.0],
            [250000.0, 800000.0, 400000.0],
        ], dtype=float)

    elif preset_name == "Blank Custom Problem":
        st.session_state.company_name = "New Organization"
        st.session_state.problem_statement = "Define your custom managerial decision problem here."
        st.session_state.currency_unit = "$"
        st.session_state.sync_alts = True
        st.session_state.include_do_nothing = True
        st.session_state.do_nothing_payoff = 0.0

        st.session_state.dt_alternatives = ["Option A", "Option B", "Option C"]
        st.session_state.dt_scenarios = ["High Demand", "Normal Demand"]
        st.session_state.dt_probabilities = np.array([
            [0.50, 0.50],
            [0.50, 0.50],
            [0.50, 0.50],
        ], dtype=float)
        st.session_state.dt_option_costs = [10.0, 15.0, 8.0]
        st.session_state.dt_payoffs = np.array([
            [30.0, 12.0],
            [40.0, 10.0],
            [22.0, 14.0],
        ], dtype=float)

        st.session_state.mcda_alternatives = ["Option A", "Option B", "Option C"]
        st.session_state.criteria = ["Criterion 1", "Criterion 2", "Criterion 3"]
        st.session_state.criteria_types = ["Cost", "Benefit", "Benefit"]
        st.session_state.ahp_matrix = np.ones((3, 3), dtype=float)
        st.session_state.topsis_matrix = np.array([
            [10.0, 8.0, 7.0],
            [15.0, 9.0, 9.0],
            [8.0,  6.0, 6.0],
        ], dtype=float)


if "initialized" not in st.session_state:
    load_preset("PayFlow (Default Project Case)")
    st.session_state.initialized = True


# ==============================================================================
# INDEPENDENT STRUCTURE HELPER FUNCTIONS
# ==============================================================================
def sync_topsis_to_dt():
    dt_alts = list(st.session_state.dt_alternatives)
    n_dt = len(dt_alts)
    n_crit = len(st.session_state.criteria)
    old_matrix = st.session_state.topsis_matrix
    n_old = old_matrix.shape[0]

    new_matrix = np.full((n_dt, n_crit), 5.0, dtype=float)
    copy_rows = min(n_dt, n_old)
    if copy_rows > 0:
        new_matrix[:copy_rows, :] = old_matrix[:copy_rows, :]

    st.session_state.mcda_alternatives = dt_alts
    st.session_state.topsis_matrix = new_matrix


def handle_sync_toggle():
    if st.session_state.sync_alts:
        sync_topsis_to_dt()


@st.fragment
def render_do_nothing_controls():
    dn_c1, dn_c2 = st.columns([1.6, 1])
    dn_c1.checkbox(
        "Include 'Do Nothing' Baseline Branch",
        key="include_do_nothing",
        help="Adds a direct 'Do Nothing' option from the decision node (Cost = 0). Automatically wins if all active options have negative Net Gain.",
    )
    dn_c2.number_input(
        f"Do Nothing Net ({st.session_state.currency_unit})",
        key="do_nothing_payoff",
        step=1.0,
        disabled=not st.session_state.include_do_nothing,
        label_visibility="collapsed",
    )


def add_dt_alternative(name: str):
    label = name.strip() or f"DT Option {len(st.session_state.dt_alternatives) + 1}"
    st.session_state.dt_alternatives.append(label)
    st.session_state.dt_option_costs.append(10.0)
    num_scen = len(st.session_state.dt_scenarios)
    st.session_state.dt_payoffs = np.vstack([st.session_state.dt_payoffs, np.full((1, num_scen), 20.0)])

    probs_mat = np.asarray(st.session_state.dt_probabilities, dtype=float)
    if probs_mat.ndim == 1:
        probs_mat = np.tile(probs_mat, (len(st.session_state.dt_alternatives) - 1, 1))
    new_prob_row = np.full((1, num_scen), 1.0 / max(num_scen, 1))
    st.session_state.dt_probabilities = np.vstack([probs_mat, new_prob_row])

    if st.session_state.sync_alts:
        st.session_state.mcda_alternatives.append(label)
        num_crit = len(st.session_state.criteria)
        st.session_state.topsis_matrix = np.vstack([st.session_state.topsis_matrix, np.full((1, num_crit), 5.0)])


def remove_dt_alternative(idx: int):
    if len(st.session_state.dt_alternatives) <= 2:
        st.warning("At least 2 alternatives are required.")
        return
    st.session_state.dt_alternatives.pop(idx)
    st.session_state.dt_option_costs.pop(idx)
    st.session_state.dt_payoffs = np.delete(st.session_state.dt_payoffs, idx, axis=0)
    st.session_state.dt_probabilities = np.delete(st.session_state.dt_probabilities, idx, axis=0)
    if st.session_state.sync_alts and idx < len(st.session_state.mcda_alternatives):
        st.session_state.mcda_alternatives.pop(idx)
        st.session_state.topsis_matrix = np.delete(st.session_state.topsis_matrix, idx, axis=0)


def add_dt_scenario(name: str):
    label = name.strip() or f"Scenario {len(st.session_state.dt_scenarios) + 1}"
    st.session_state.dt_scenarios.append(label)
    m = len(st.session_state.dt_alternatives)
    probs_mat = np.asarray(st.session_state.dt_probabilities, dtype=float)
    if probs_mat.ndim == 1:
        probs_mat = np.tile(probs_mat, (m, 1))
    st.session_state.dt_probabilities = np.hstack([probs_mat, np.zeros((m, 1))])
    st.session_state.dt_payoffs = np.hstack([st.session_state.dt_payoffs, np.full((m, 1), 15.0)])


def remove_dt_scenario(idx: int):
    if len(st.session_state.dt_scenarios) <= 1:
        st.warning("At least 1 scenario is required.")
        return
    st.session_state.dt_scenarios.pop(idx)
    st.session_state.dt_probabilities = np.delete(st.session_state.dt_probabilities, idx, axis=1)
    st.session_state.dt_payoffs = np.delete(st.session_state.dt_payoffs, idx, axis=1)


def add_mcda_alternative(name: str):
    label = name.strip() or f"Alternative {len(st.session_state.mcda_alternatives) + 1}"
    st.session_state.mcda_alternatives.append(label)
    num_crit = len(st.session_state.criteria)
    st.session_state.topsis_matrix = np.vstack([st.session_state.topsis_matrix, np.full((1, num_crit), 5.0)])
    if st.session_state.sync_alts:
        st.session_state.dt_alternatives.append(label)
        st.session_state.dt_option_costs.append(10.0)
        num_scen = len(st.session_state.dt_scenarios)
        st.session_state.dt_payoffs = np.vstack([st.session_state.dt_payoffs, np.full((1, num_scen), 20.0)])
        probs_mat = np.asarray(st.session_state.dt_probabilities, dtype=float)
        new_prob_row = np.full((1, num_scen), 1.0 / max(num_scen, 1))
        st.session_state.dt_probabilities = np.vstack([probs_mat, new_prob_row])


def remove_mcda_alternative(idx: int):
    if len(st.session_state.mcda_alternatives) <= 2:
        st.warning("At least 2 alternatives are required.")
        return
    st.session_state.mcda_alternatives.pop(idx)
    st.session_state.topsis_matrix = np.delete(st.session_state.topsis_matrix, idx, axis=0)
    if st.session_state.sync_alts and idx < len(st.session_state.dt_alternatives):
        st.session_state.dt_alternatives.pop(idx)
        st.session_state.dt_option_costs.pop(idx)
        st.session_state.dt_payoffs = np.delete(st.session_state.dt_payoffs, idx, axis=0)
        st.session_state.dt_probabilities = np.delete(st.session_state.dt_probabilities, idx, axis=0)


def add_criterion(name: str, c_type: str):
    label = name.strip() or f"Criterion {len(st.session_state.criteria) + 1}"
    st.session_state.criteria.append(label)
    st.session_state.criteria_types.append(c_type)

    n = st.session_state.ahp_matrix.shape[0]
    new_ahp = np.ones((n + 1, n + 1), dtype=float)
    new_ahp[:n, :n] = st.session_state.ahp_matrix
    st.session_state.ahp_matrix = new_ahp

    m = len(st.session_state.mcda_alternatives)
    st.session_state.topsis_matrix = np.hstack([st.session_state.topsis_matrix, np.full((m, 1), 5.0)])


def remove_criterion(idx: int):
    if len(st.session_state.criteria) <= 2:
        st.warning("At least 2 criteria are required for AHP & TOPSIS.")
        return
    st.session_state.criteria.pop(idx)
    st.session_state.criteria_types.pop(idx)
    st.session_state.ahp_matrix = np.delete(
        np.delete(st.session_state.ahp_matrix, idx, axis=0), idx, axis=1
    )
    st.session_state.topsis_matrix = np.delete(st.session_state.topsis_matrix, idx, axis=1)


# ==============================================================================
# SIDEBAR: PRESETS & TECHNIQUE SELECTION
# ==============================================================================
with st.sidebar:
    st.header("⚙️ DSS Control Panel")
    selected_preset = st.selectbox(
        "Case Study / Template",
        [
            "PayFlow (Default Project Case)",
            "Nada's Bakery (Option-Specific Probs)",
            "Blank Custom Problem",
        ],
        index=0,
    )
    if st.button("Load / Reset Case", width="stretch"):
        load_preset(selected_preset)
        st.rerun()

    st.divider()
    st.subheader("Active Decision Techniques")
    use_dt = st.checkbox("1. Decision Tree (EMV / Net Gain)", value=True)
    use_ahp = st.checkbox("2. AHP (Criteria Weighting)", value=True)
    use_topsis = st.checkbox("3. TOPSIS (Multi-Criteria Ranking)", value=True)

    if not (use_dt or use_ahp or use_topsis):
        st.error("Select at least one technique.")

    st.divider()
    st.toggle(
        "Link Alternative Rows Between DT & TOPSIS",
        key="sync_alts",
        on_change=handle_sync_toggle,
        help="Keep ON when both models evaluate the same alternatives; turn OFF to customize DT rows and TOPSIS rows independently.",
    )


# ==============================================================================
# MAIN HEADER
# ==============================================================================
st.title("📊 Interactive Decision Support System (DSS)")
st.markdown(
    f"**Organization:** `{st.session_state.company_name}` | "
    "**Methods:** Decision Tree (Expected Value), Analytical Hierarchy Process (AHP), & TOPSIS"
)

tab_a, tab_b, tab_c, tab_d = st.tabs([
    "A. Problem Definition",
    "B. Data Input & Structure",
    "C. Step-by-Step Calculations",
    "D. Results & Recommendation",
])

# ==============================================================================
# SECTION A: PROBLEM DEFINITION
# ==============================================================================
with tab_a:
    st.header("A. Problem Definition & Independent Model Structures")
    col1, col2 = st.columns([2.2, 1])
    with col1:
        st.session_state.company_name = st.text_input(
            "Company / Organization Name", value=st.session_state.company_name
        )
        st.session_state.problem_statement = st.text_area(
            "Business Problem Statement", value=st.session_state.problem_statement, height=90
        )
    with col2:
        st.session_state.currency_unit = st.text_input(
            "Financial Unit (e.g., $M, £, M EGP)", value=st.session_state.currency_unit
        )
        st.metric("Decision Tree Alternatives", len(st.session_state.dt_alternatives))
        st.metric("AHP / TOPSIS Criteria", len(st.session_state.criteria))

    st.divider()
    box_dt, box_mcda = st.columns(2)

    with box_dt:
        with st.container(border=True):
            st.subheader("🌳 1. Decision Tree Structure")
            st.caption("Customize Decision Tree rows (alternatives) and columns (states of nature).")

            render_do_nothing_controls()

            st.markdown("**A. Decision Tree Rows (Alternatives)**")
            for i, alt in enumerate(st.session_state.dt_alternatives):
                c_name, c_del = st.columns([4.5, 1])
                new_alt = c_name.text_input(
                    f"DT Alt {i+1}", value=alt, key=f"dt_alt_name_{i}", label_visibility="collapsed"
                )
                if st.session_state.sync_alts:
                    if len(st.session_state.dt_alternatives) != len(st.session_state.mcda_alternatives):
                        sync_topsis_to_dt()
                    success, err, dt_updated, mcda_updated = sync_rename_alternatives(
                        st.session_state.dt_alternatives,
                        st.session_state.mcda_alternatives,
                        i,
                        new_alt,
                    )
                    if success:
                        st.session_state.dt_alternatives = dt_updated
                        st.session_state.mcda_alternatives = mcda_updated
                    else:
                        st.session_state.dt_alternatives[i] = new_alt
                        st.session_state.mcda_alternatives[i] = new_alt
                else:
                    st.session_state.dt_alternatives[i] = new_alt

                if c_del.button("🗑️", key=f"del_dt_alt_{i}", help="Remove DT Row"):
                    remove_dt_alternative(i)
                    st.rerun()

            add_da1, add_da2 = st.columns([3, 1.2])
            new_dt_alt = add_da1.text_input("New DT Alt", placeholder="Add Decision Tree row...", label_visibility="collapsed")
            if add_da2.button("➕ Row", key="btn_add_dt_alt", width="stretch"):
                add_dt_alternative(new_dt_alt)
                st.rerun()

            st.divider()
            st.markdown("**B. Decision Tree Columns (Scenarios / States of Nature)**")
            for s_idx, scen in enumerate(st.session_state.dt_scenarios):
                s_name_col, s_del_col = st.columns([4.5, 1])
                new_scen = s_name_col.text_input(
                    f"DT Scenario {s_idx+1}", value=scen, key=f"dt_scen_name_{s_idx}", label_visibility="collapsed"
                )
                st.session_state.dt_scenarios[s_idx] = new_scen
                if s_del_col.button("🗑️", key=f"del_dt_scen_{s_idx}", help="Remove Scenario Column"):
                    remove_dt_scenario(s_idx)
                    st.rerun()

            add_ds1, add_ds2 = st.columns([3, 1.2])
            new_dt_scen = add_ds1.text_input("New Scenario", placeholder="Add Scenario column...", label_visibility="collapsed")
            if add_ds2.button("➕ Col", key="btn_add_dt_scen", width="stretch"):
                add_dt_scenario(new_dt_scen)
                st.rerun()

    with box_mcda:
        with st.container(border=True):
            st.subheader("⚖️ 2. AHP & TOPSIS Structure")
            st.caption("Customize AHP pairwise matrix & TOPSIS rows/columns without affecting the Decision Tree.")

            st.markdown("**A. TOPSIS Rows (Alternatives)**")
            for i, alt in enumerate(st.session_state.mcda_alternatives):
                c_name, c_del = st.columns([4.5, 1])
                if st.session_state.sync_alts:
                    c_name.text_input(
                        f"MCDA Alt Synced {i+1}",
                        value=alt,
                        key=f"mcda_alt_synced_{i}_{alt}",
                        label_visibility="collapsed",
                        disabled=True,
                    )
                else:
                    new_alt = c_name.text_input(
                        f"MCDA Alt {i+1}",
                        value=alt,
                        key=f"mcda_alt_name_{i}",
                        label_visibility="collapsed",
                    )
                    st.session_state.mcda_alternatives[i] = new_alt

                if c_del.button("🗑️", key=f"del_mcda_alt_{i}", help="Remove TOPSIS Row"):
                    remove_mcda_alternative(i)
                    st.rerun()

            if not st.session_state.sync_alts:
                add_ma1, add_ma2 = st.columns([3, 1.2])
                new_mcda_alt = add_ma1.text_input("New TOPSIS Alt", placeholder="Add TOPSIS row...", label_visibility="collapsed")
                if add_ma2.button("➕ Row", key="btn_add_mcda_alt", width="stretch"):
                    add_mcda_alternative(new_mcda_alt)
                    st.rerun()
            else:
                st.caption("ℹ️ Row names are linked to Decision Tree alternatives (toggle off in sidebar to decouple).")

            st.divider()
            st.markdown("**B. AHP & TOPSIS Columns (Evaluation Criteria)**")
            for j, crit in enumerate(st.session_state.criteria):
                c_name, c_type, c_del = st.columns([3, 1.8, 1])
                new_crit = c_name.text_input(
                    f"Criterion {j+1}", value=crit, key=f"crit_rename_{j}", label_visibility="collapsed"
                )
                st.session_state.criteria[j] = new_crit

                current_type = st.session_state.criteria_types[j]
                new_type = c_type.selectbox(
                    f"Type {j+1}",
                    ["Cost", "Benefit"],
                    index=0 if current_type == "Cost" else 1,
                    key=f"crit_type_{j}",
                    label_visibility="collapsed",
                )
                st.session_state.criteria_types[j] = new_type

                if c_del.button("🗑️", key=f"del_crit_{j}", help="Remove Criterion"):
                    remove_criterion(j)
                    st.rerun()

            add_cr1, add_cr2, add_cr3 = st.columns([2.5, 1.5, 1.2])
            new_crit_input = add_cr1.text_input("New Criterion", placeholder="Add Criterion...", label_visibility="collapsed")
            new_crit_type = add_cr2.selectbox("New Type", ["Cost", "Benefit"], label_visibility="collapsed")
            if add_cr3.button("➕ Col", key="btn_add_crit", width="stretch"):
                add_criterion(new_crit_input, new_crit_type)
                st.rerun()


# ==============================================================================
# SECTION B: DATA INPUT
# ==============================================================================
with tab_b:
    st.header("B. Interactive Data Input")
    st.info("Edit any number directly inside the tables below. All matrices and rankings recalculate automatically.")

    dt_schema_key = f"dt_{'_'.join(st.session_state.dt_alternatives)}_{'_'.join(st.session_state.dt_scenarios)}"
    ahp_schema_key = f"ahp_{'_'.join(st.session_state.criteria)}"
    topsis_schema_key = f"topsis_{'_'.join(st.session_state.mcda_alternatives)}_{'_'.join(st.session_state.criteria)}_{'_'.join(st.session_state.criteria_types)}"

    dt_probs_valid = True
    if use_dt:
        st.subheader("1. Decision Tree Inputs (Option Cost, Per-Option Probabilities & Payoffs)")
        st.caption("Enter the probabilities and payoffs for **each option independently**. Every row's probabilities must sum to 1.00.")

        probs_mat = np.asarray(st.session_state.dt_probabilities, dtype=float)
        if probs_mat.ndim == 1:
            probs_mat = np.tile(probs_mat, (len(st.session_state.dt_alternatives), 1))
            st.session_state.dt_probabilities = probs_mat

        dt_input_dict = {
            "Alternative": st.session_state.dt_alternatives,
            f"Option Cost ({st.session_state.currency_unit})": st.session_state.dt_option_costs,
        }
        for s_idx, s_name in enumerate(st.session_state.dt_scenarios):
            dt_input_dict[f"Prob: {s_name}"] = probs_mat[:, s_idx]
        for s_idx, s_name in enumerate(st.session_state.dt_scenarios):
            dt_input_dict[f"Payoff: {s_name} ({st.session_state.currency_unit})"] = st.session_state.dt_payoffs[:, s_idx]

        df_dt_edit = pd.DataFrame(dt_input_dict)
        edited_dt = st.data_editor(
            df_dt_edit,
            disabled=["Alternative"],
            hide_index=True,
            width="stretch",
            key=dt_schema_key,
        )

        st.session_state.dt_option_costs = edited_dt[f"Option Cost ({st.session_state.currency_unit})"].astype(float).tolist()
        for s_idx, s_name in enumerate(st.session_state.dt_scenarios):
            st.session_state.dt_probabilities[:, s_idx] = edited_dt[f"Prob: {s_name}"].astype(float).values
        for s_idx, s_name in enumerate(st.session_state.dt_scenarios):
            col_label = f"Payoff: {s_name} ({st.session_state.currency_unit})"
            st.session_state.dt_payoffs[:, s_idx] = edited_dt[col_label].astype(float).values

        # Validate every option's probability row independently
        prob_errors = []
        p_check = st.session_state.dt_probabilities
        if not np.all(np.isfinite(p_check)):
            prob_errors.append("Probabilities must be finite numbers (no NaN or infinity).")
        if np.any(p_check < 0):
            prob_errors.append("Probabilities cannot be negative.")
        if np.any(p_check > 1):
            prob_errors.append("Probabilities cannot exceed 1.0.")
        for i, alt_name in enumerate(st.session_state.dt_alternatives):
            row_sum = float(np.sum(p_check[i]))
            if not np.isclose(row_sum, 1.0, atol=1e-4):
                prob_errors.append(
                    f"Probabilities for **{alt_name}** must sum to 1.00 (current sum: {row_sum:.4f})."
                )

        if prob_errors:
            for err in prob_errors:
                st.error(f"❌ {err}")
            st.info("Fix probabilities above to enable Decision Tree calculation.")
            dt_probs_valid = False
        else:
            st.success("✅ All option probability rows sum to **1.00**.")
            dt_probs_valid = True

        st.divider()

    if use_ahp:
        st.subheader("2. AHP Pairwise Comparison Matrix (Saaty 1–9 Scale)")
        st.caption(
            "Edit the upper-right triangle (row vs. column importance: 1 = Equal, 3 = Moderate, 5 = Strong, 7 = Very Strong, 9 = Extreme). "
            "Lower-left reciprocals (1/x) auto-sync immediately."
        )
        n_crit = len(st.session_state.criteria)
        df_ahp_input = pd.DataFrame(
            st.session_state.ahp_matrix,
            index=st.session_state.criteria,
            columns=st.session_state.criteria,
        )
        edited_ahp = st.data_editor(
            df_ahp_input,
            width="stretch",
            key=ahp_schema_key,
        )

        raw_ahp = edited_ahp.to_numpy(dtype=float)
        synced_ahp = st.session_state.ahp_matrix.copy()
        for i in range(n_crit):
            synced_ahp[i, i] = 1.0
            for j in range(i + 1, n_crit):
                val = raw_ahp[i, j] if raw_ahp[i, j] > 0 else 1.0
                synced_ahp[i, j] = val
                synced_ahp[j, i] = 1.0 / val
        st.session_state.ahp_matrix = synced_ahp

        st.divider()

    if use_topsis:
        st.subheader("3. TOPSIS Performance Matrix (Raw Criteria Scores)")
        col_labels = [
            f"{c} [{t}]" for c, t in zip(st.session_state.criteria, st.session_state.criteria_types)
        ]
        df_topsis_input = pd.DataFrame(
            st.session_state.topsis_matrix,
            columns=col_labels,
        )
        df_topsis_input.insert(0, "Alternative", st.session_state.mcda_alternatives)

        edited_topsis = st.data_editor(
            df_topsis_input,
            disabled=["Alternative"],
            hide_index=True,
            width="stretch",
            key=topsis_schema_key,
        )
        st.session_state.topsis_matrix = edited_topsis[col_labels].to_numpy(dtype=float)


# ==============================================================================
# EXECUTE MATHEMATICAL ENGINE
# ==============================================================================
if use_dt and dt_probs_valid:
    dt_output = calculate_decision_tree(
        alternatives=st.session_state.dt_alternatives,
        option_costs=st.session_state.dt_option_costs,
        payoffs=st.session_state.dt_payoffs,
        probabilities=st.session_state.dt_probabilities,
        scenario_names=st.session_state.dt_scenarios,
        include_do_nothing=st.session_state.include_do_nothing,
        do_nothing_payoff=st.session_state.do_nothing_payoff,
    )
else:
    dt_output = {
        "results_df": pd.DataFrame(),
        "prob_sum": 0.0,
        "is_valid_prob": dt_probs_valid if use_dt else True,
        "probs_error": "Probabilities invalid" if use_dt and not dt_probs_valid else None,
        "best_alternative": None,
        "best_net_gain": 0.0,
    }

ahp_output = calculate_ahp(
    pairwise_matrix=st.session_state.ahp_matrix,
    criteria_names=st.session_state.criteria,
)

if use_ahp and ahp_output["is_consistent"]:
    active_weights = ahp_output["weights"]
    ahp_weights_valid = True
elif use_ahp and not ahp_output["is_consistent"]:
    active_weights = np.ones(len(st.session_state.criteria)) / len(st.session_state.criteria)
    ahp_weights_valid = False
else:
    active_weights = np.ones(len(st.session_state.criteria)) / len(st.session_state.criteria)
    ahp_weights_valid = True

topsis_output = None
topsis_error = None
if use_topsis:
    try:
        topsis_output = calculate_topsis(
            decision_matrix=st.session_state.topsis_matrix,
            weights=active_weights,
            criteria_types=st.session_state.criteria_types,
            alternatives=st.session_state.mcda_alternatives,
            criteria_names=st.session_state.criteria,
        )
    except ValueError as e:
        topsis_error = str(e)
        topsis_output = {
            "results_df": pd.DataFrame(),
            "normalized_df": pd.DataFrame(),
            "weighted_df": pd.DataFrame(),
            "ideals_df": pd.DataFrame(),
            "best_alternative": None,
            "best_score": 0.0,
        }


# ==============================================================================
# SECTION C: STEP-BY-STEP CALCULATIONS & VISUAL DECISION TREE
# ==============================================================================
with tab_c:
    st.header("C. Step-by-Step Mathematical Verification")

    if use_dt:
        st.subheader("1. Decision Tree Calculations (EV & Net Gain)")
        if dt_probs_valid:
            st.latex(r"EV_i = \sum_{j=1}^{k} P_{ij} \times \text{Payoff}_{ij}, \qquad \text{Net Gain}_i = EV_i - \text{Option Cost}_i")
            st.dataframe(dt_output["results_df"].style.format(precision=3), width="stretch", hide_index=True)
        else:
            st.error("❌ Decision Tree calculation blocked: invalid probabilities. See Tab B for details.")
            if dt_output.get("probs_error"):
                st.caption(f"Reason: {dt_output['probs_error']}")

        if dt_probs_valid and not dt_output["results_df"].empty:
            with st.expander("🌳 View Visual Decision Tree Diagram", expanded=True):
                fig_tree = go.Figure()

                n_alts = len(st.session_state.dt_alternatives)
                n_scens = len(st.session_state.dt_scenarios)
                has_dn = st.session_state.include_do_nothing

                alt_top_labels = []
                alt_sub_labels = []
                max_alt_chars = 18
                for i, alt in enumerate(st.session_state.dt_alternatives):
                    cost = st.session_state.dt_option_costs[i]
                    ev_val = dt_output["results_df"].loc[i, "Expected Value (EV)"]
                    ng_val = dt_output["results_df"].loc[i, "Net Gain (EV - Cost)"]
                    top_txt = f"{alt}"
                    sub_txt = f"Cost: -{cost:.2f} | EV: {ev_val:.2f} | Net: {ng_val:.2f}"
                    alt_top_labels.append(top_txt)
                    alt_sub_labels.append(sub_txt)
                    max_alt_chars = max(max_alt_chars, len(top_txt), len(sub_txt))

                all_scen_labels = [
                    [
                        f"{scen} (P = {st.session_state.dt_probabilities[i, j]:.2f})"
                        for j, scen in enumerate(st.session_state.dt_scenarios)
                    ]
                    for i in range(n_alts)
                ]
                max_scen_chars = max(
                    [len(s) for row in all_scen_labels for s in row] + [16]
                )

                max_payoff_chars = max(
                    [
                        len(f"{st.session_state.dt_payoffs[i, j]:.2f} {st.session_state.currency_unit}")
                        for i in range(n_alts)
                        for j in range(n_scens)
                    ]
                    + [len(f"Net: {st.session_state.do_nothing_payoff:.2f} {st.session_state.currency_unit}") + 2]
                )

                alt_flat_width = max(4.2, max_alt_chars * 0.145)
                scen_flat_width = max(3.6, max_scen_chars * 0.155)
                payoff_box_width = max(1.8, max_payoff_chars * 0.165)

                x_root = 0.0
                x_elbow_1 = 0.9
                x_chance = x_elbow_1 + alt_flat_width + 0.55
                x_elbow_2 = x_chance + 0.85
                x_leaf = x_elbow_2 + scen_flat_width + 0.35
                x_max_bound = x_leaf + payoff_box_width + 0.6

                leaf_step = 1.45
                alt_gap = 1.25

                y_cursor = 0.0
                alt_y_positions = []
                leaf_y_positions = []

                for i in range(n_alts):
                    scen_ys = [y_cursor - j * leaf_step for j in range(n_scens)]
                    leaf_y_positions.append(scen_ys)
                    alt_y_positions.append(float(np.mean(scen_ys)))
                    y_cursor -= (max(n_scens, 1) - 1) * leaf_step + leaf_step + alt_gap

                dn_y = y_cursor if has_dn else None
                all_y = alt_y_positions + ([dn_y] if has_dn else [])
                root_y = float(np.mean(all_y)) if all_y else 0.0

                for i, alt in enumerate(st.session_state.dt_alternatives):
                    is_winner = alt == dt_output["best_alternative"]
                    branch_color = "#ff7f0e" if is_winner else "#64748b"
                    branch_width = 3.0 if is_winner else 1.8
                    ay = alt_y_positions[i]

                    fig_tree.add_trace(go.Scatter(
                        x=[x_root, x_elbow_1, x_chance - 0.35],
                        y=[root_y, ay, ay],
                        mode="lines",
                        line=dict(color=branch_color, width=branch_width),
                        hoverinfo="skip",
                        showlegend=False,
                    ))

                    alt_label_x = (x_elbow_1 + (x_chance - 0.45)) / 2
                    fig_tree.add_annotation(
                        x=alt_label_x,
                        y=ay,
                        text=(
                            f"<b>{alt_top_labels[i]}</b><br>"
                            f"<span style='font-size:11px;color:#475569;'>{alt_sub_labels[i]}</span>"
                        ),
                        showarrow=False,
                        yshift=22,
                        font=dict(size=12, color="#d96500" if is_winner else "#1e293b"),
                    )

                    scen_label_x = (x_elbow_2 + x_leaf) / 2
                    for j, scen_txt in enumerate(all_scen_labels[i]):
                        payoff = st.session_state.dt_payoffs[i, j]
                        ly = leaf_y_positions[i][j]

                        fig_tree.add_trace(go.Scatter(
                            x=[x_chance + 0.35, x_elbow_2, x_leaf],
                            y=[ay, ly, ly],
                            mode="lines",
                            line=dict(color="#94a3b8", width=1.6),
                            hoverinfo="skip",
                            showlegend=False,
                        ))

                        fig_tree.add_annotation(
                            x=scen_label_x,
                            y=ly,
                            text=scen_txt,
                            showarrow=False,
                            yshift=13,
                            font=dict(size=11, color="#334155"),
                        )

                        fig_tree.add_annotation(
                            x=x_leaf + 0.18,
                            y=ly,
                            text=f"<b>{payoff:.2f} {st.session_state.currency_unit}</b>",
                            xanchor="left",
                            showarrow=False,
                            bgcolor="#f8fafc",
                            bordercolor="#cbd5e1",
                            borderwidth=1,
                            borderpad=5,
                            font=dict(size=11, color="#0f172a"),
                        )

                if has_dn:
                    dn_winner = dt_output["best_alternative"] == "Do Nothing"
                    dn_val = st.session_state.do_nothing_payoff
                    dn_color = "#ff7f0e" if dn_winner else "#64748b"

                    fig_tree.add_trace(go.Scatter(
                        x=[x_root, x_elbow_1, x_leaf],
                        y=[root_y, dn_y, dn_y],
                        mode="lines",
                        line=dict(color=dn_color, width=3.0 if dn_winner else 1.8, dash="dot" if not dn_winner else "solid"),
                        hoverinfo="skip",
                        showlegend=False,
                    ))
                    fig_tree.add_annotation(
                        x=(x_elbow_1 + x_leaf) / 2,
                        y=dn_y,
                        text="<b>Do Nothing</b> (Cost: 0.00)",
                        showarrow=False,
                        yshift=14,
                        font=dict(size=12, color="#d96500" if dn_winner else "#475569"),
                    )
                    fig_tree.add_annotation(
                        x=x_leaf + 0.18,
                        y=dn_y,
                        text=f"<b>Net: {dn_val:.2f} {st.session_state.currency_unit}</b>",
                        xanchor="left",
                        showarrow=False,
                        bgcolor="#fff7ed" if dn_winner else "#f8fafc",
                        bordercolor="#ff7f0e" if dn_winner else "#cbd5e1",
                        borderwidth=1.5 if dn_winner else 1,
                        borderpad=5,
                        font=dict(size=11, color="#d96500" if dn_winner else "#0f172a"),
                    )

                fig_tree.add_annotation(
                    x=x_root,
                    y=root_y,
                    text="<b>Decision</b>",
                    showarrow=False,
                    bgcolor="#1f77b4",
                    bordercolor="#155a8a",
                    borderwidth=2,
                    borderpad=10,
                    font=dict(size=12, color="white"),
                    hovertext=f"{st.session_state.company_name} Decision",
                )

                chance_colors = [
                    "#ff7f0e" if alt == dt_output["best_alternative"] else "#e2e8f0"
                    for alt in st.session_state.dt_alternatives
                ]
                chance_borders = [
                    "#d96500" if alt == dt_output["best_alternative"] else "#64748b"
                    for alt in st.session_state.dt_alternatives
                ]
                chance_text_colors = [
                    "white" if alt == dt_output["best_alternative"] else "#1e293b"
                    for alt in st.session_state.dt_alternatives
                ]

                fig_tree.add_trace(go.Scatter(
                    x=[x_chance] * n_alts,
                    y=alt_y_positions,
                    mode="markers+text",
                    marker=dict(
                        symbol="circle",
                        size=32,
                        color=chance_colors,
                        line=dict(color=chance_borders, width=2),
                    ),
                    text=[f"<b>{i+1}</b>" for i in range(n_alts)],
                    textposition="middle center",
                    textfont=dict(size=12, color=chance_text_colors),
                    hovertext=[
                        f"{alt}: EV = {dt_output['results_df'].loc[i, 'Expected Value (EV)']:.2f}, "
                        f"Net Gain = {dt_output['results_df'].loc[i, 'Net Gain (EV - Cost)']:.2f}"
                        for i, alt in enumerate(st.session_state.dt_alternatives)
                    ],
                    hoverinfo="text",
                    showlegend=False,
                ))

                total_leaf_rows = n_alts * max(n_scens, 1) + (1 if has_dn else 0)
                y_min_bound = (dn_y if has_dn else leaf_y_positions[-1][-1]) - 1.1
                y_max_bound = leaf_y_positions[0][0] + 1.3

                fig_tree.update_layout(
                    height=max(460, int(total_leaf_rows * 72 + n_alts * 35)),
                    margin=dict(l=55, r=40, t=30, b=25),
                    xaxis=dict(visible=False, range=[-1.1, x_max_bound]),
                    yaxis=dict(visible=False, range=[y_min_bound, y_max_bound]),
                    plot_bgcolor="white",
                )

                st.plotly_chart(fig_tree, width="stretch")

    if use_ahp:
        st.divider()
        st.subheader("2. AHP Normalized Matrix, Weights & Consistency Verification")
        c_left, c_right = st.columns([1.4, 1])
        with c_left:
            st.markdown("**Column-Normalized Pairwise Matrix**")
            st.dataframe(ahp_output["normalized_df"].style.format("{:.4f}"), width="stretch")
        with c_right:
            st.markdown("**Derived Priority Weights**")
            st.dataframe(
                ahp_output["weights_df"].style.format({"Weight": "{:.4f}", "Weight (%)": "{:.2f}%"}),
                width="stretch",
                hide_index=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lambda Max (λ_max)", f"{ahp_output['lambda_max']:.4f}")
        m2.metric("Consistency Index (CI)", f"{ahp_output['ci']:.4f}")
        m3.metric("Random Index (RI)", f"{ahp_output['ri']:.2f}")
        m4.metric("Consistency Ratio (CR)", f"{ahp_output['cr']:.4f}")

        if ahp_output["is_consistent"]:
            st.success(f"✅ Consistency Check Passed: CR = {ahp_output['cr']:.4f} < 0.10 (Judgments are consistent).")
        else:
            st.warning(f"⚠️ Consistency Warning: CR = {ahp_output['cr']:.4f} ≥ 0.10. Revise pairwise comparisons for better consistency.")
            if use_topsis:
                st.info("ℹ️ AHP weights are inconsistent (CR ≥ 0.10). TOPSIS uses equal weights instead.")

    if use_topsis:
        st.divider()
        st.subheader("3. TOPSIS Step-by-Step Matrices")
        if topsis_error:
            st.error(f"❌ TOPSIS calculation failed: {topsis_error}")
        else:
            if not ahp_weights_valid and use_ahp:
                st.warning("⚠️ TOPSIS used equal weights because AHP consistency ratio (CR) ≥ 0.10.")
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Step 1: Vector-Normalized Matrix (R)**")
                st.dataframe(topsis_output["normalized_df"].style.format("{:.4f}"), width="stretch")
            with t2:
                st.markdown("**Step 2: Weighted Normalized Matrix (V = W × R)**")
                st.dataframe(topsis_output["weighted_df"].style.format("{:.4f}"), width="stretch")

            st.markdown("**Step 3: Ideal Best (V+) and Ideal Worst (V-) Reference Solutions**")
            st.dataframe(topsis_output["ideals_df"].style.format("{:.4f}"), width="stretch")

            st.markdown("**Step 4 & 5: Euclidean Distances (S+, S-) & Closeness Coefficient (Ci)**")
            st.dataframe(
                topsis_output["results_df"].style.format({
                    "S+ (Dist to Ideal Best)": "{:.4f}",
                    "S- (Dist to Ideal Worst)": "{:.4f}",
                    "TOPSIS Score (Ci)": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )


# ==============================================================================
# SECTION D: FINAL RESULTS, CHARTS & EXECUTIVE RECOMMENDATION
# ==============================================================================
with tab_d:
    st.header("D. Final Results & Cross-Technique Comparison")

    kpi_cols = st.columns(3)
    if use_dt:
        if dt_probs_valid and dt_output["best_alternative"]:
            kpi_cols[0].metric(
                "🌳 Decision Tree Winner",
                dt_output["best_alternative"],
                f"Net Gain: {dt_output['best_net_gain']:.2f} {st.session_state.currency_unit}",
            )
        else:
            kpi_cols[0].metric("🌳 Decision Tree Winner", "—", "Probabilities invalid")
    if use_ahp:
        top_crit_idx = int(np.argmax(ahp_output["weights"]))
        kpi_cols[1].metric(
            "⚖️ Top AHP Criterion",
            st.session_state.criteria[top_crit_idx],
            f"Weight: {ahp_output['weights'][top_crit_idx]*100:.1f}%",
        )
    if use_topsis:
        if topsis_error:
            kpi_cols[2].metric("🎯 TOPSIS Winner", "—", "Calculation error")
        elif topsis_output["best_alternative"]:
            if use_ahp and not ahp_weights_valid:
                delta = f"Score (Ci): {topsis_output['best_score']:.3f} (equal weights)"
            else:
                delta = f"Score (Ci): {topsis_output['best_score']:.3f}"
            kpi_cols[2].metric(
                "🎯 TOPSIS Winner",
                topsis_output["best_alternative"],
                delta,
            )
        else:
            kpi_cols[2].metric("🎯 TOPSIS Winner", "—", "No valid result")

    st.divider()

    st.subheader("1. Side-by-Side Ranking Comparison")
    c_dt_tbl, c_top_tbl = st.columns(2)
    if use_dt:
        with c_dt_tbl:
            st.markdown("**Decision Tree Ranking (Including Baseline)**")
            if dt_probs_valid and not dt_output["results_df"].empty:
                st.dataframe(
                    dt_output["results_df"][["Alternative", "Option Cost", "Expected Value (EV)", "Net Gain (EV - Cost)", "Rank"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Decision Tree not calculated: invalid probabilities.")
    if use_topsis:
        with c_top_tbl:
            st.markdown("**TOPSIS Ranking**")
            if topsis_error:
                st.error(f"❌ TOPSIS calculation failed: {topsis_error}")
            elif not topsis_output["results_df"].empty:
                st.dataframe(
                    topsis_output["results_df"][["Alternative", "TOPSIS Score (Ci)", "Rank"]],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("TOPSIS not calculated: check input data.")

    st.subheader("2. Visual Decision Analytics")
    ch1, ch2 = st.columns(2)

    with ch1:
        if use_dt and dt_probs_valid and not dt_output["results_df"].empty:
            fig_dt = px.bar(
                dt_output["results_df"],
                x="Alternative",
                y="Net Gain (EV - Cost)",
                color="Alternative",
                title=f"Decision Tree Net Gain ({st.session_state.currency_unit})",
                text_auto=".2f",
            )
            fig_dt.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_dt, width="stretch")
        elif use_dt:
            st.info("Decision Tree chart not available: invalid probabilities.")

    with ch2:
        if use_topsis and not topsis_error and not topsis_output["results_df"].empty:
            fig_t = px.bar(
                topsis_output["results_df"],
                x="Alternative",
                y="TOPSIS Score (Ci)",
                color="Alternative",
                title="TOPSIS Closeness Coefficient (Ci)",
                text_auto=".3f",
            )
            st.plotly_chart(fig_t, width="stretch")
        elif use_topsis:
            st.info("TOPSIS chart not available: check input data or AHP consistency.")

    st.subheader("3. Automated Managerial Recommendation & Rank Divergence Explanation")
    ahp_topsis_recommendation_allowed = (not use_ahp) or ahp_weights_valid
    if use_dt and use_topsis and dt_probs_valid and not topsis_error and ahp_topsis_recommendation_allowed:
        dt_winner = dt_output["best_alternative"]
        topsis_winner = topsis_output["best_alternative"]

        if dt_winner is None or topsis_winner is None:
            st.info("Recommendation not available: incomplete results.")
        elif dt_winner == "Do Nothing":
            st.warning(
                f"**Capital Preservation Alert — 'Do Nothing' Recommended by Decision Tree:** "
                f"Every active option yields a Net Gain below the baseline ({st.session_state.do_nothing_payoff:.2f} {st.session_state.currency_unit}). "
                f"From a probabilistic financial standpoint, **{st.session_state.company_name}** should avoid investing right now, "
                f"whereas if management must pick an active option based on multi-criteria trade-offs, TOPSIS favors **{topsis_winner}** (Ci = {topsis_output['best_score']:.3f})."
            )
        elif dt_winner == topsis_winner:
            st.success(
                f"**Unanimous Recommendation — {dt_winner}:** Both probabilistic financial analysis "
                f"(Decision Tree Net Gain = {dt_output['best_net_gain']:.2f} {st.session_state.currency_unit}) "
                f"and multi-criteria trade-off evaluation (TOPSIS Ci = {topsis_output['best_score']:.3f}) "
                f"converge on **{dt_winner}** as the optimal choice for **{st.session_state.company_name}**."
            )
        else:
            if use_ahp and ahp_weights_valid:
                weight_note = f"AHP weights (CR = {ahp_output['cr']:.4f})"
            elif use_ahp and not ahp_weights_valid:
                weight_note = "equal weights (AHP inconsistent, CR ≥ 0.10)"
            else:
                weight_note = "equal weights (AHP not used)"

            st.info(
                f"**Why Do the Two Techniques Recommend Different Alternatives?**\n\n"
                f"* **Decision Tree Recommends `{dt_winner}` (Net Gain: {dt_output['best_net_gain']:.2f} {st.session_state.currency_unit}):** "
                f"Decision Tree evaluates **probabilistic financial risk** using each option's own scenario probabilities. "
                f"`{dt_winner}` generates superior expected monetary payoff under its probability profile, outweighing its initial option cost.\n"
                f"* **TOPSIS Recommends `{topsis_winner}` (TOPSIS Score: {topsis_output['best_score']:.3f}):** "
                f"TOPSIS evaluates **deterministic multi-criteria balance** weighted by {weight_note} "
                f"({', '.join([f'{c}: {w*100:.1f}%' for c, w in zip(st.session_state.criteria, active_weights)])}). "
                f"`{topsis_winner}` sits closest to the Ideal Best solution across all weighted cost and benefit dimensions simultaneously.\n\n"
                f"**Executive Takeaway:** Choose **`{dt_winner}`** if maximizing expected monetary return under scenario uncertainty is the primary mandate; "
                f"choose **`{topsis_winner}`** if balanced multi-criteria efficiency and budget discipline take priority."
            )
    elif use_dt and use_topsis and use_ahp and not ahp_weights_valid:
        st.info(
            "Cross-technique AHP–TOPSIS recommendation not available: "
            "AHP consistency ratio (CR) ≥ 0.10. "
            "TOPSIS runs with equal weights but integrated recommendation is suppressed. "
            "Fix AHP pairwise comparisons to enable integrated recommendation."
        )
    elif use_dt and use_topsis:
        st.info("Cross-technique recommendation not available: fix probability or TOPSIS input errors above.")
