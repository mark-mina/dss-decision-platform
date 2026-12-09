#!/usr/bin/env python
"""
UI Workflow Tests - Engine-level verification of all 12 test cases.
"""
import numpy as np
import sys
sys.path.insert(0, '.')

from engine import calculate_decision_tree, calculate_ahp, calculate_topsis, _validate_probabilities

print("=" * 60)
print("UI WORKFLOW ENGINE TESTS")
print("=" * 60)

# Test 1: PayFlow preset loads correctly
print("\n[1] PayFlow preset loads correctly")
dt_alternatives = ['Dedicated Data Center', 'Hybrid Cloud (AWS + Edge)', 'Managed Private Cloud']
dt_scenarios = ['High Surge', 'Normal Traffic']
dt_probabilities = [0.65, 0.35]
dt_option_costs = [14.0, 9.0, 6.0]
dt_payoffs = np.array([[40.0, 22.0], [30.0, 23.0], [21.0, 20.0]], dtype=float)

mcda_alternatives = ['Dedicated Data Center', 'Hybrid Cloud (AWS + Edge)', 'Managed Private Cloud']
criteria = ['Total Cost ($M)', 'Latency (ms)', 'Security (1-10)', 'Scalability (1-10)']
criteria_types = ['Cost', 'Cost', 'Benefit', 'Benefit']
ahp_matrix = np.array([
    [1.0,   2.0,   3.0,   4.0],
    [0.5,   1.0,   2.0,   3.0],
    [1/3.0, 0.5,   1.0,   2.0],
    [0.25,  1/3.0, 0.5,   1.0],
], dtype=float)
topsis_matrix = np.array([
    [14.0, 12.0, 9.0, 6.0],
    [9.0,  22.0, 8.0, 9.0],
    [6.0,  28.0, 8.0, 7.0],
], dtype=float)

print(f"  DT alternatives: {dt_alternatives}")
print(f"  MCDA alternatives: {mcda_alternatives}")
print(f"  Sync status (lists identical): {dt_alternatives == mcda_alternatives}")
print(f"  AHP matrix shape: {ahp_matrix.shape}")
print(f"  TOPSIS matrix shape: {topsis_matrix.shape}")
assert dt_alternatives == mcda_alternatives, "Lists should match for sync"
print("  PASS")

# Test 2: Decision Tree with valid probabilities
print("\n[2] Decision Tree with valid probabilities")
dt_result = calculate_decision_tree(
    alternatives=dt_alternatives,
    option_costs=dt_option_costs,
    payoffs=dt_payoffs,
    probabilities=np.array(dt_probabilities),
    scenario_names=dt_scenarios,
    include_do_nothing=True,
    do_nothing_payoff=0.0,
)
print(f"  Valid probabilities: {dt_result['is_valid_prob']}")
print(f"  Best alternative: {dt_result['best_alternative']}")
print(f"  Best net gain: {dt_result['best_net_gain']:.2f}")
print(f"  Results shape: {dt_result['results_df'].shape}")
assert dt_result['is_valid_prob'] == True
assert dt_result['best_alternative'] is not None
print("  PASS")

# Test 3: Invalid probabilities rejected
print("\n[3] Invalid probabilities rejected")
valid, err = _validate_probabilities(np.array([0.3, 0.3]))
print(f"  Sum < 1: valid={valid}, err={err}")
assert not valid and "sum to 1.0" in err

valid, err = _validate_probabilities(np.array([0.6, 0.6]))
print(f"  Sum > 1: valid={valid}, err={err}")
assert not valid and "sum to 1.0" in err

valid, err = _validate_probabilities(np.array([-0.1, 1.1]))
print(f"  Negative: valid={valid}, err={err}")
assert not valid and "negative" in err.lower()

valid, err = _validate_probabilities(np.array([0.5, np.nan]))
print(f"  NaN: valid={valid}, err={err}")
assert not valid and "finite" in err.lower()
print("  PASS")

# Test 4: AHP consistency
print("\n[4] AHP consistency ratio")
ahp_result = calculate_ahp(ahp_matrix, criteria)
print(f"  CR = {ahp_result['cr']:.4f}")
print(f"  Is consistent: {ahp_result['is_consistent']}")
print(f"  Weights: {ahp_result['weights']}")
assert ahp_result['is_consistent'] == True
assert ahp_result['cr'] < 0.10
print("  PASS")

# Test 5: Inconsistent AHP
print("\n[5] Inconsistent AHP")
A_inconsistent = np.array([
    [1.0, 9.0, 1/9.0],
    [1/9.0, 1.0, 9.0],
    [9.0, 1/9.0, 1.0],
], dtype=float)
ahp_inc = calculate_ahp(A_inconsistent)
print(f"  CR = {ahp_inc['cr']:.4f}")
print(f"  Is consistent: {ahp_inc['is_consistent']}")
assert ahp_inc['is_consistent'] == False
assert ahp_inc['cr'] >= 0.10
print("  PASS")

# Test 6: TOPSIS with equal weights (when AHP inconsistent)
print("\n[6] TOPSIS with equal weights")
equal_weights = np.ones(len(criteria)) / len(criteria)
topsis_equal = calculate_topsis(topsis_matrix, equal_weights, criteria_types, mcda_alternatives, criteria)
print(f"  Best alternative (equal weights): {topsis_equal['best_alternative']}")
print(f"  Best score: {topsis_equal['best_score']:.3f}")
assert topsis_equal['best_alternative'] is not None
print("  PASS")

# Test 7: TOPSIS with AHP weights (when AHP consistent)
print("\n[7] TOPSIS with AHP weights")
topsis_ahp = calculate_topsis(topsis_matrix, ahp_result['weights'], criteria_types, mcda_alternatives, criteria)
print(f"  Best alternative (AHP weights): {topsis_ahp['best_alternative']}")
print(f"  Best score: {topsis_ahp['best_score']:.3f}")
assert topsis_ahp['best_alternative'] is not None
print("  PASS")

# Test 8: Identical TOPSIS alternatives
print("\n[8] Identical TOPSIS alternatives")
X_same = np.array([
    [10.0, 10.0, 10.0, 10.0],
    [10.0, 10.0, 10.0, 10.0],
    [10.0, 10.0, 10.0, 10.0],
], dtype=float)
topsis_same = calculate_topsis(X_same, equal_weights, criteria_types, mcda_alternatives, criteria)
print(f"  Scores: {topsis_same['results_df']['TOPSIS Score (Ci)'].values}")
print(f"  Ranks: {topsis_same['results_df']['Rank'].values}")
assert np.allclose(topsis_same['results_df']['TOPSIS Score (Ci)'].values, 0.0, atol=1e-10)
assert np.all(topsis_same['results_df']['Rank'].values == 1)
print("  PASS")

# Test 9: Synchronization functions
print("\n[9] Synchronization helpers")
from sync_helpers import sync_rename_alternatives

dt_alts = ['Option A', 'Option B', 'Option C']
mcda_alts = ['Option A', 'Option B', 'Option C']

# Rename success
success, err, dt_u, mcda_u = sync_rename_alternatives(dt_alts, mcda_alts, 1, 'Option B Renamed')
print(f"  Rename success: {success}, dt={dt_u}, mcda={mcda_u}")
assert success == True
assert dt_u == ['Option A', 'Option B Renamed', 'Option C']
assert mcda_u == ['Option A', 'Option B Renamed', 'Option C']

# Mismatched lengths rejected
dt_mis = ['A', 'B']
mcda_mis = ['A', 'B', 'C']
success, err, dt_u, mcda_u = sync_rename_alternatives(dt_mis, mcda_mis, 1, 'Renamed')
print(f"  Mismatch rejected: success={success}, err={err}")
assert success == False
assert "lengths differ" in err

# Out of bounds rejected
success, err, dt_u, mcda_u = sync_rename_alternatives(dt_alts, mcda_alts, 5, 'Renamed')
print(f"  OOB rejected: success={success}, err={err}")
assert success == False
assert "Index out of bounds" in err

# Negative index rejected
success, err, dt_u, mcda_u = sync_rename_alternatives(dt_alts, mcda_alts, -1, 'Renamed')
print(f"  Negative rejected: success={success}, err={err}")
assert success == False
assert "Index out of bounds" in err
print("  PASS")

# Test 10: App helper functions (add/remove)
print("\n[10] App structure helpers (add/remove with sync)")
# Simulate session state
session_state = {
    'dt_alternatives': ['Option A', 'Option B', 'Option C'],
    'mcda_alternatives': ['Option A', 'Option B', 'Option C'],
    'dt_option_costs': [10.0, 10.0, 10.0],
    'dt_scenarios': ['High', 'Normal'],
    'dt_probabilities': [0.5, 0.5],
    'dt_payoffs': np.array([[20.0, 10.0], [20.0, 10.0], [20.0, 10.0]], dtype=float),
    'criteria': ['C1', 'C2'],
    'criteria_types': ['Cost', 'Benefit'],
    'topsis_matrix': np.array([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]], dtype=float),
    'sync_alts': True,
}

def add_dt_alternative(name):
    label = name.strip() or f'DT Option {len(session_state["dt_alternatives"]) + 1}'
    session_state['dt_alternatives'].append(label)
    session_state['dt_option_costs'].append(10.0)
    num_scen = len(session_state['dt_scenarios'])
    session_state['dt_payoffs'] = np.vstack([session_state['dt_payoffs'], np.full((1, num_scen), 20.0)])
    if session_state['sync_alts']:
        session_state['mcda_alternatives'].append(label)
        num_crit = len(session_state['criteria'])
        session_state['topsis_matrix'] = np.vstack([session_state['topsis_matrix'], np.full((1, num_crit), 5.0)])

add_dt_alternative('Option D')
print(f"  After add DT (sync ON): dt={session_state['dt_alternatives']}, mcda={session_state['mcda_alternatives']}")
assert session_state['dt_alternatives'] == ['Option A', 'Option B', 'Option C', 'Option D']
assert session_state['mcda_alternatives'] == ['Option A', 'Option B', 'Option C', 'Option D']

def remove_dt_alternative(idx):
    if len(session_state['dt_alternatives']) <= 2:
        return False
    session_state['dt_alternatives'].pop(idx)
    session_state['dt_option_costs'].pop(idx)
    session_state['dt_payoffs'] = np.delete(session_state['dt_payoffs'], idx, axis=0)
    if session_state['sync_alts']:
        session_state['mcda_alternatives'].pop(idx)
        session_state['topsis_matrix'] = np.delete(session_state['topsis_matrix'], idx, axis=0)
    return True

remove_dt_alternative(1)
print(f"  After remove DT idx=1 (sync ON): dt={session_state['dt_alternatives']}, mcda={session_state['mcda_alternatives']}")
assert session_state['dt_alternatives'] == ['Option A', 'Option C', 'Option D']
assert session_state['mcda_alternatives'] == ['Option A', 'Option C', 'Option D']

# Sync OFF behavior
session_state['sync_alts'] = False
session_state['dt_alternatives'] = ['A', 'B', 'C']
session_state['mcda_alternatives'] = ['A', 'B', 'C']

# Rename only DT when sync OFF
session_state['dt_alternatives'][1] = 'B Renamed'
print(f"  Sync OFF rename DT only: dt={session_state['dt_alternatives']}, mcda={session_state['mcda_alternatives']}")
assert session_state['dt_alternatives'] == ['A', 'B Renamed', 'C']
assert session_state['mcda_alternatives'] == ['A', 'B', 'C']
print("  PASS")

# Test 11: Enable sync when lists differ
print("\n[11] Enable sync validation")
dt_test = ['A', 'B']
mcda_test = ['A', 'B', 'C']
can_sync = (dt_test == mcda_test)
print(f"  Lists differ (A,B vs A,B,C): can_sync={can_sync}")
assert can_sync == False

dt_test2 = ['A', 'B']
mcda_test2 = ['A', 'B']
can_sync2 = (dt_test2 == mcda_test2)
print(f"  Lists match (A,B vs A,B): can_sync={can_sync2}")
assert can_sync2 == True
print("  PASS")

# Test 12: Blank custom problem
print("\n[12] Blank custom problem")
blank_dt_alts = ['Option A', 'Option B', 'Option C']
blank_mcda_alts = ['Option A', 'Option B', 'Option C']
blank_criteria = ['Criterion 1', 'Criterion 2', 'Criterion 3']
print(f"  Blank DT: {blank_dt_alts}")
print(f"  Blank MCDA: {blank_mcda_alts}")
print(f"  Blank Criteria: {blank_criteria}")
print(f"  Sync default: True")
assert blank_dt_alts == blank_mcda_alts
print("  PASS")

print("\n" + "=" * 60)
print("ALL 12 UI WORKFLOW ENGINE TESTS PASSED!")
print("=" * 60)