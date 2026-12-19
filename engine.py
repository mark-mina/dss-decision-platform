import numpy as np
import pandas as pd

# Standard Saaty Random Index (RI) values for n = 1 to 15
SAATY_RI = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59
}


def _validate_probabilities(probs: np.ndarray, alternatives=None) -> tuple[bool, str | None]:
    """
    Validate 2D per-option probability matrix (m, k).
    Every alternative row must contain finite probabilities in [0, 1] that sum to 1.0.
    """
    if not np.all(np.isfinite(probs)):
        return False, "Probabilities must be finite numbers (no NaN or infinity)."
    if np.any(probs < 0):
        return False, "Probabilities cannot be negative."
    if np.any(probs > 1):
        return False, "Probabilities cannot exceed 1.0."

    for i in range(probs.shape[0]):
        row_sum = float(np.sum(probs[i]))
        if not np.isclose(row_sum, 1.0, atol=1e-4):
            label = alternatives[i] if alternatives and i < len(alternatives) else f"Option {i+1}"
            return False, f"Probabilities for '{label}' must sum to 1.0 (current sum: {row_sum:.4f})."
    return True, None


def calculate_decision_tree(
    alternatives,
    option_costs,
    payoffs,
    probabilities,
    scenario_names=None,
    include_do_nothing=False,
    do_nothing_payoff=0.0,
):
    """
    Course Method Decision Tree (Expected Value & Net Gain = EV - Option Cost).
    Every alternative has its own probability row in `probabilities` (num_alts x num_scenarios):
      - EV_i = sum_j (P_ij * Payoff_ij)
      - Net_Gain_i = EV_i - Option_Cost_i
    """
    alts_list = list(alternatives)
    costs = np.asarray(option_costs, dtype=float)
    payoff_matrix = np.asarray(payoffs, dtype=float)
    probs_matrix = np.asarray(probabilities, dtype=float)

    num_alts, num_scenarios = payoff_matrix.shape
    if probs_matrix.ndim == 1:
        probs_matrix = np.tile(probs_matrix, (num_alts, 1))

    if scenario_names is None:
        scenario_names = [f"Scenario {j+1}" for j in range(num_scenarios)]

    probs_valid, probs_error = _validate_probabilities(probs_matrix, alts_list)
    prob_sum = float(np.mean(np.sum(probs_matrix, axis=1))) if num_alts > 0 else 0.0

    if probs_valid:
        ev = np.sum(payoff_matrix * probs_matrix, axis=1)
        net_gain = ev - costs
    else:
        ev = np.zeros(num_alts, dtype=float)
        net_gain = np.zeros(num_alts, dtype=float)

    # Build results table with per-option probabilities and payoffs
    data = {"Alternative": alts_list, "Option Cost": list(costs)}
    for j, s_name in enumerate(scenario_names):
        data[f"P({s_name})"] = list(probs_matrix[:, j])
        data[f"Payoff: {s_name}"] = list(payoff_matrix[:, j])

    data["Expected Value (EV)"] = list(ev)
    data["Net Gain (EV - Cost)"] = list(net_gain)

    if include_do_nothing:
        data["Alternative"].append("Do Nothing")
        data["Option Cost"].append(0.0)
        for j, s_name in enumerate(scenario_names):
            data[f"P({s_name})"].append(np.nan)
            data[f"Payoff: {s_name}"].append(float(do_nothing_payoff))
        data["Expected Value (EV)"].append(float(do_nothing_payoff))
        data["Net Gain (EV - Cost)"].append(float(do_nothing_payoff))

    all_net_gains = np.asarray(data["Net Gain (EV - Cost)"], dtype=float)
    ranks = pd.Series(all_net_gains).rank(ascending=False, method="min").astype(int).tolist()
    data["Rank"] = ranks

    df_results = pd.DataFrame(data)
    best_idx = int(np.argmax(all_net_gains)) if len(all_net_gains) > 0 else 0

    return {
        "results_df": df_results,
        "prob_sum": prob_sum,
        "is_valid_prob": probs_valid,
        "probs_error": probs_error,
        "probs_matrix": probs_matrix,
        "best_alternative": data["Alternative"][best_idx] if len(data["Alternative"]) > 0 else None,
        "best_net_gain": float(all_net_gains[best_idx]) if len(all_net_gains) > 0 else 0.0,
    }


def calculate_ahp(pairwise_matrix, criteria_names=None):
    """
    Analytical Hierarchy Process (AHP) using standard column-normalization method.
    """
    A = np.asarray(pairwise_matrix, dtype=float)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("AHP pairwise matrix must be square.")
    if not np.all(np.isfinite(A)):
        raise ValueError("AHP pairwise matrix contains non-finite values (NaN or infinity).")
    if np.any(A <= 0):
        raise ValueError("AHP pairwise matrix must contain strictly positive values.")

    n = A.shape[0]
    if criteria_names is None:
        criteria_names = [f"Criterion {i+1}" for i in range(n)]
    elif len(criteria_names) != n:
        raise ValueError("Number of criteria names must match matrix dimension.")

    col_sums = np.sum(A, axis=0)
    normalized_matrix = A / col_sums
    weights = np.mean(normalized_matrix, axis=1)

    if n <= 2:
        lambda_max = float(n)
        ci = 0.0
        cr = 0.0
    else:
        weighted_sum = A @ weights
        consistency_vector = weighted_sum / weights
        lambda_max = float(np.mean(consistency_vector))
        ci = float((lambda_max - n) / (n - 1))
        ri = SAATY_RI.get(n, 1.59)
        cr = float(ci / ri) if ri > 0 else 0.0

    is_consistent = bool(cr < 0.10)

    df_weights = pd.DataFrame({
        "Criterion": criteria_names,
        "Weight": weights,
        "Weight (%)": weights * 100.0
    })

    df_normalized = pd.DataFrame(
        normalized_matrix,
        index=criteria_names,
        columns=criteria_names
    )

    return {
        "weights": weights,
        "weights_df": df_weights,
        "normalized_df": df_normalized,
        "lambda_max": lambda_max,
        "ci": ci,
        "cr": cr,
        "is_consistent": is_consistent,
        "ri": SAATY_RI.get(n, 1.59)
    }


def calculate_topsis(decision_matrix, weights, criteria_types, alternatives=None, criteria_names=None):
    """
    TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution).
    """
    X = np.asarray(decision_matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    m, n = X.shape

    if alternatives is None:
        alternatives = [f"Alt {i+1}" for i in range(m)]
    if criteria_names is None:
        criteria_names = [f"Criterion {j+1}" for j in range(n)]

    if not np.all(np.isfinite(X)):
        raise ValueError("TOPSIS decision matrix contains non-finite values (NaN or infinity).")

    if not np.all(np.isfinite(w)):
        raise ValueError("TOPSIS weights contain non-finite values (NaN or infinity).")

    if not np.isclose(np.sum(w), 1.0) and np.sum(w) > 0:
        w = w / np.sum(w)

    max_abs = np.max(np.abs(X))
    X_scaled = X / max_abs if max_abs > 0 else X

    denom = np.sqrt(np.sum(X_scaled ** 2, axis=0))
    denom = np.where(denom == 0, 1.0, denom)
    R = X_scaled / denom
    V = R * w

    v_plus = np.zeros(n)
    v_minus = np.zeros(n)

    for j, c_type in enumerate(criteria_types):
        if str(c_type).strip().lower() in ["benefit", "max", "maximize"]:
            v_plus[j] = np.max(V[:, j])
            v_minus[j] = np.min(V[:, j])
        else:
            v_plus[j] = np.min(V[:, j])
            v_minus[j] = np.max(V[:, j])

    s_plus = np.sqrt(np.sum((V - v_plus) ** 2, axis=1))
    s_minus = np.sqrt(np.sum((V - v_minus) ** 2, axis=1))

    total_dist = s_plus + s_minus
    c_score = np.divide(s_minus, total_dist, out=np.zeros_like(s_minus), where=total_dist != 0)

    ranks = pd.Series(c_score).rank(ascending=False, method="min").astype(int).tolist()

    df_norm = pd.DataFrame(R, index=alternatives, columns=criteria_names)
    df_weighted = pd.DataFrame(V, index=alternatives, columns=criteria_names)
    df_ideals = pd.DataFrame(
        [v_plus, v_minus],
        index=["Ideal Best (V+)", "Ideal Worst (V-)"],
        columns=criteria_names
    )

    df_results = pd.DataFrame({
        "Alternative": alternatives,
        "S+ (Dist to Ideal Best)": s_plus,
        "S- (Dist to Ideal Worst)": s_minus,
        "TOPSIS Score (Ci)": c_score,
        "Rank": ranks
    })

    best_idx = int(np.argmax(c_score))

    return {
        "normalized_df": df_norm,
        "weighted_df": df_weighted,
        "ideals_df": df_ideals,
        "results_df": df_results,
        "best_alternative": alternatives[best_idx],
        "best_score": float(c_score[best_idx])
    }
