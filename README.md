# DSS Decision Platform

**[🚀 Live Demo](https://dss-decision-platform.streamlit.app/)**

An interactive Decision Support System (DSS) built with Streamlit that combines probabilistic financial analysis (Decision Tree) with deterministic multi-criteria decision analysis (AHP + TOPSIS). AHP derives criteria weights from pairwise comparisons; TOPSIS uses those weights to rank alternatives by proximity to an ideal solution. When AHP is inconsistent (CR ≥ 0.10), TOPSIS falls back to equal weights while suppressing only the AHP-integrated recommendation — ordinary equal-weight TOPSIS results remain available. The platform supports structured problem definition, synchronized data entry, step-by-step mathematical verification, and automated cross-technique recommendations.

**Deployment:** The application is publicly hosted on [Streamlit Community Cloud](https://streamlit.io/cloud).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Decision-Making Methodology](#decision-making-methodology)
4. [Application Workflow](#application-workflow)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Installation and Setup](#installation-and-setup)
8. [How to Use](#how-to-use)
9. [Testing](#testing)
10. [Validation and Limitations](#validation-and-limitations)
11. [Future Improvements](#future-improvements)
12. [License](#license)
13. [Academic Context](#academic-context)

---

## Project Overview

The DSS Decision Platform helps managers and analysts evaluate multiple alternatives under uncertainty by combining probabilistic financial analysis (Decision Tree) with deterministic multi-criteria decision analysis (AHP → TOPSIS). AHP derives criteria weights from pairwise comparisons with consistency verification; TOPSIS then ranks alternatives by proximity to an ideal solution using those AHP-derived weights. When AHP is inconsistent or disabled, TOPSIS falls back to equal weights and the AHP-integrated recommendation is suppressed. The application is designed around a **PayFlow case study** (cloud hosting architecture selection) but supports fully custom problems.

**Intended users:** Business analysts, operations researchers, management students, and decision-makers who need transparent, reproducible multi-method evaluation.

**Core purpose:** Provide a single interface where:
- Decision Tree quantifies expected monetary outcomes under probabilistic scenarios
- AHP derives criteria weights from pairwise comparisons with consistency verification
- TOPSIS ranks alternatives using AHP-derived weights (or equal weights as fallback); the AHP-integrated recommendation is available only when AHP is consistent

---

## Key Features

| Feature | Implementation |
|---------|----------------|
| **Decision Tree (EMV / Net Gain)** | Expected Value = Σ P<sub>j</sub> × Payoff<sub>ij</sub>; Net Gain = EV − Option Cost. Optional "Do Nothing" baseline branch with configurable payoff. |
| **AHP (Criteria Weighting)** | Column-normalized pairwise matrix (Saaty 1–9 scale). Computes λ<sub>max</sub>, Consistency Index (CI), Consistency Ratio (CR) using Saaty's Random Index table (n=1..15). CR < 0.10 threshold. |
| **TOPSIS (Multi-Criteria Ranking)** | Vector normalization (scale-invariant, column-wise), weighted matrix V = R ⊙ w (column-wise Hadamard product), ideal best/worst solutions, Euclidean distances S<sup>+</sup>/S<sup>−</sup>, closeness coefficient C<sub>i</sub> = S<sup>−</sup>/(S<sup>+</sup>+S<sup>−</sup>). |
| **AHP–TOPSIS Integration** | When AHP is consistent (CR < 0.10), TOPSIS uses AHP-derived weights and the integrated AHP–TOPSIS recommendation is available. When inconsistent (CR ≥ 0.10), TOPSIS falls back to equal weights; the integrated recommendation is suppressed with an explanation. When AHP is disabled, TOPSIS runs with equal weights as an ordinary TOPSIS recommendation (not AHP-integrated). |
| **Synchronization** | Optional linking of alternative rows between Decision Tree and TOPSIS. When enabled, add/remove/rename operations update both lists identically. Validation prevents enabling sync when lists differ in count, order, or names. |
| **Presets** | "PayFlow (Default Project Case)" — 3 alternatives, 2 scenarios, 4 criteria with realistic data. "Blank Custom Problem" — minimal starting structure for user-defined problems. |
| **Step-by-Step Verification** | Tab C displays all intermediate matrices: normalized AHP, priority weights, consistency metrics, TOPSIS R/V/ideal/distance matrices. |
| **Visualizations** | Plotly decision tree diagram (orthogonal branches), bar charts for Net Gain and TOPSIS scores. |
| **Automated Recommendation** | Compares Decision Tree winner vs. TOPSIS winner; explains divergence; handles "Do Nothing" dominance case. |

---

## Decision-Making Methodology

### Decision Tree (Expected Monetary Value)

- **Structure:** Decision node → chance nodes (scenarios with probabilities) → payoff leaves.
- **Computation:** For each alternative *i*, EV<sub>i</sub> = Σ<sub>j</sub> P<sub>j</sub> × Payoff<sub>ij</sub>. Net Gain = EV − Option Cost.
- **Do Nothing Baseline:** Optional branch with zero cost and user-defined payoff. If all active alternatives yield negative Net Gain, "Do Nothing" is recommended.
- **Validation:** Probabilities must be finite, in [0, 1], and sum to 1.0 (atol=1e-4). Invalid probabilities block calculation and recommendation.

### Analytical Hierarchy Process (AHP)

- **Input:** Square pairwise comparison matrix *A* (n×n) with a<sub>ij</sub> ∈ {1/9, ..., 1, ..., 9}, a<sub>ji</sub> = 1/a<sub>ij</sub>, a<sub>ii</sub> = 1.
- **Normalization:** Column-normalized matrix Ã = A / Σ<sub>i</sub> a<sub>ij</sub>.
- **Weights:** Priority vector w = row means of Ã.
- **Consistency:**
  - λ<sub>max</sub> = mean((A·w) / w)
  - CI = (λ<sub>max</sub> − n) / (n − 1) for n > 2; CI = 0 for n ≤ 2
  - CR = CI / RI(n) using Saaty's RI table
- **Threshold:** CR < 0.10 indicates acceptable consistency.
- **Validation:** Matrix must be square, strictly positive, finite. Criteria names must match dimension.

### TOPSIS

- **Normalization:** Input matrix X is scaled by max |X| to prevent overflow. Vector normalization per column: R<sub>ij</sub> = X<sub>scaled,ij</sub> / √(Σ<sub>k</sub> X<sub>scaled,kj</sub><sup>2</sup>). Column-wise Euclidean norm computed via `sqrt(sum(X_scaled^2, axis=0))`.
- **Weighted Matrix:** Column-wise multiplication by weights: V<sub>ij</sub> = R<sub>ij</sub> × w<sub>j</sub>. Implemented via NumPy broadcasting (`R * w`) where `w` is shape `(n,)` and `R` is shape `(m, n)`. Weights auto-normalized to sum 1 if not already.
- **Ideal Solutions:** V<sup>+</sup><sub>j</sub> = max<sub>i</sub> V<sub>ij</sub> (benefit) or min<sub>i</sub> V<sub>ij</sub> (cost); V<sup>−</sup><sub>j</sub> = opposite.
- **Distances:** S<sup>+</sup><sub>i</sub> = ||V<sub>i</sub> − V<sup>+</sup>||<sub>2</sub>; S<sup>−</sup><sub>i</sub> = ||V<sub>i</sub> − V<sup>−</sup>||<sub>2</sub>.
- **Closeness:** C<sub>i</sub> = S<sup>−</sup><sub>i</sub> / (S<sup>+</sup><sub>i</sub> + S<sup>−</sup><sub>i</sub>). Divide-by-zero handled via `np.divide(where=)`.

### AHP–TOPSIS Relationship

| AHP State | TOPSIS Weights | Recommendation |
|-----------|----------------|----------------|
| Consistent (CR < 0.10) | AHP-derived | AHP-integrated recommendation available |
| Inconsistent (CR ≥ 0.10) | Equal (1/n) | TOPSIS runs with equal weights; AHP-integrated recommendation suppressed with explanation |
| AHP disabled | Equal (1/n) | Ordinary TOPSIS recommendation (no AHP integration) |

---

## Application Workflow

The interface uses four tabs:

### Tab A: Problem Definition
- Company name, problem statement, currency unit.
- **Decision Tree structure:** Alternatives (rows), scenarios (columns), add/remove/rename with sync-aware validation.
- **AHP/TOPSIS structure:** Alternatives (rows), criteria (columns with Cost/Benefit type), add/remove/rename. Row editing disabled when sync ON.
- Sidebar: Preset selector (PayFlow / Blank), technique toggles (DT, AHP, TOPSIS), sync toggle with validation.

### Tab B: Data Input
- **Decision Tree:** Scenario probabilities (validated in real time), option costs, payoff matrix (editable table).
- **AHP:** Pairwise comparison matrix (upper triangle editable; lower triangle auto-reciprocal; diagonal fixed at 1).
- **TOPSIS:** Raw performance scores per alternative per criterion (editable table).
- All edits recalculate downstream results immediately. When AHP is inconsistent, Tab C shows a warning that TOPSIS is using equal weights.

### Tab C: Step-by-Step Calculations
- **Decision Tree:** EV/Net Gain table, LaTeX formula, interactive Plotly decision tree diagram.
- **AHP:** Normalized matrix, priority weights, λ<sub>max</sub>, CI, RI, CR with pass/fail indicator.
- **TOPSIS:** R (normalized), V (weighted), V<sup>+</sup>/V<sup>−</sup>, S<sup>+</sup>/S<sup>−</sup>, C<sub>i</sub> scores and ranks. Warning shown when equal weights used due to AHP inconsistency.

### Tab D: Results & Recommendation
- KPI cards: DT winner (Net Gain), top AHP criterion (weight), TOPSIS winner (C<sub>i</sub> with weight source noted: "AHP weights" or "equal weights").
- Side-by-side ranking tables.
- Bar charts: DT Net Gain, TOPSIS C<sub>i</sub>.
- Automated recommendation text covering:
  - Unanimous agreement (DT and TOPSIS converge)
  - Divergence with rationale (DT winner vs. TOPSIS winner)
  - "Do Nothing" capital preservation case (DT baseline dominates)
  - AHP-integrated recommendation available only when AHP consistent; suppressed with explanation when inconsistent

---

## Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| Web Framework | Streamlit |
| Numerical Computing | NumPy |
| Data Manipulation | Pandas |
| Visualization | Plotly (Express + Graph Objects) |
| Testing | Python `unittest` |

Dependencies listed in `requirements.txt`:
```
streamlit
numpy
pandas
plotly
```

---

## Project Structure

```
dss-decision-platform/
├── app.py                      # Main Streamlit application (UI, workflow, callbacks)
├── engine.py                   # Pure mathematical functions (DT, AHP, TOPSIS)
├── sync_helpers.py             # Pure synchronization logic (rename validation)
├── requirements.txt            # Python dependencies
├── test_regression.py          # Unit tests: validation, DT, AHP, TOPSIS, sync
├── test_engine_workflows.py    # Engine-level workflow checks (12 scenarios)
├── .gitignore                  # Excludes venv/, __pycache__/, *.pyc, .DS_Store
└── README.md                   # This file
```

### File Responsibilities

- **app.py** — Session state management, UI rendering, input validation, engine orchestration, result presentation. ~1050 lines.
- **engine.py** — Three pure functions: `calculate_decision_tree`, `calculate_ahp`, `calculate_topsis` + internal `_validate_probabilities`. No Streamlit dependencies. ~245 lines.
- **sync_helpers.py** — Single pure function `sync_rename_alternatives` for atomic rename validation. ~50 lines.
- **test_regression.py** — 33 unit tests across 5 test classes using `unittest`.
- **test_engine_workflows.py** — 12 integration-style workflow tests exercising engine functions with PayFlow/Blank data structures.

---

## Installation and Setup

### Prerequisites
- Python 3.10 or higher
- Git (for cloning)
- Windows PowerShell (commands below use PS syntax)

### Commands

```powershell
# 1. Clone the repository
git clone https://github.com/mark-mina/dss-decision-platform.git
cd dss-decision-platform

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch the application
python -m streamlit run app.py
```

The application opens at `http://localhost:8501` by default.

---

## How to Use

1. **Launch** the app (see Installation).
2. **Select preset** in sidebar: "PayFlow (Default Project Case)" loads a complete cloud hosting evaluation; "Blank Custom Problem" starts empty.
3. **Choose active techniques** (DT, AHP, TOPSIS) via sidebar checkboxes.
4. **Tab A — Problem Definition:** Edit company name, problem statement, currency. Add/remove/rename alternatives and criteria. Toggle "Link Alternative Rows Between DT & TOPSIS" to synchronize row operations.
5. **Tab B — Data Input:**
   - Set scenario probabilities (must sum to 1.0).
   - Edit option costs and payoffs in the DT table.
   - Fill AHP pairwise comparisons (upper triangle only).
   - Enter TOPSIS performance scores.
6. **Tab C — Calculations:** Review step-by-step matrices, consistency metrics, and the visual decision tree.
7. **Tab D — Results:** Read KPI cards, ranking tables, charts, and the automated recommendation with divergence explanation.
8. **Iterate:** Any input change recalculates instantly. Use "Load / Reset Case" in sidebar to restore a preset.

---

## Testing

Two test suites exist:

### 1. Regression Tests (`test_regression.py`)
**33 unit tests** covering:
- Probability validation (9 tests): valid, sum<1, sum>1, negative, NaN, ±inf, boundary tolerances
- Decision Tree (3 tests): valid calculation, invalid probability blocking, Do Nothing inclusion
- AHP (8 tests): PayFlow matrix weights/CR, perfectly consistent matrix, inconsistent matrix, non-square, non-finite, zero/negative, criteria count mismatch
- TOPSIS (10 tests): normal, negative values, zero column, identical alternatives, extreme values, non-finite matrix/weights, weight normalization, zero weights
- Synchronization (5 tests): rename success, mismatch rejection, OOB rejection, negative index rejection, unsynced DT-only rename

**Run:**
```powershell
python -m unittest test_regression -v
```

### 2. Engine Workflow Checks (`test_engine_workflows.py`)
**12 engine-level checks** exercising the calculation engine with data structures matching the PayFlow and Blank presets:
1. PayFlow preset data structures load correctly
2. Decision Tree with valid probabilities produces results
3. Invalid probabilities rejected with correct errors
4. AHP consistency ratio on PayFlow matrix (CR ≈ 0.0115)
5. Inconsistent AHP detected (CR > 0.10)
6. TOPSIS with equal weights (fallback)
7. TOPSIS with AHP weights (consistent case)
8. Identical TOPSIS alternatives produce tied scores/ranks
9. Synchronization helpers (rename success + rejection cases)
10. App add/remove helpers with sync ON/OFF (simulated session-state operations)
11. Sync enable validation (lists must match)
12. Blank custom problem structure

**Run:**
```powershell
python test_engine_workflows.py
```

### Important Testing Notes
- **No browser/UI automation tests exist.** The engine workflow checks verify mathematical logic and data transformations at the engine level. They do not execute Streamlit widget callbacks, rendering, or browser interactions.
- Synchronization add/remove scenarios (tests 10, 11) simulate session-state mutations in Python; they do not test the actual Streamlit button callbacks or UI behavior.
- Test counts (33 regression + 12 engine checks) reflect actual executed tests at time of writing. They do not imply exhaustive coverage of all numerical edge cases or input combinations.
- To add browser-based testing, Playwright or Selenium would be required (not currently installed).

---

## Validation and Limitations

### Implemented Validation
| Area | Rules |
|------|-------|
| Probabilities | Finite, ∈ [0,1], sum = 1.0 (atol=1e-4) |
| AHP Matrix | Square, strictly positive, finite, criteria names match dimension |
| TOPSIS Matrix | Finite values; weights finite; weights auto-normalized to sum 1 |
| Synchronization | Rename only allowed when lists match in length; index bounds checked; negative indices rejected |
| Sync Toggle | Cannot enable when DT and MCDA alternative lists differ in count, order, or names |
| Minimums | ≥2 alternatives (DT & MCDA), ≥1 scenario (DT), ≥2 criteria (AHP/TOPSIS) |

### Known Limitations
- **No sensitivity analysis** — single-point estimates only.
- **No probabilistic TOPSIS** — criteria weights treated as deterministic.
- **AHP scale fixed** — Saaty 1–9 only; no custom scale support.
- **No data persistence** — session state lost on reload; no export/import.
- **No built-in authentication or shared persistent storage** — each browser session has independent Streamlit session state; the application does not provide multi-user management or database-backed persistence.
- **Visual decision tree** — layout is algorithmic; very large trees (many alternatives × scenarios) may overlap.
- **Equal-weight fallback** — when AHP inconsistent, TOPSIS runs with equal weights but the AHP-integrated recommendation is suppressed; user must revise pairwise comparisons to re-enable.
- **Numerical precision** — float64 used throughout; extreme values (≈1e150) handled via max-abs scaling but not arbitrary precision.
- **No optimization/solver** — platform evaluates given alternatives; does not generate new ones.

---

## Future Improvements

*These are potential enhancements, not implemented features.*

- **Sensitivity analysis** — tornado charts, probability/payoff range sweeps
- **Export/import** — JSON or Excel serialization of problem definitions
- **Extended AHP** — geometric mean method, eigenvalue method alternative, group aggregation
- **Additional MCDA methods** — PROMETHEE, ELECTRE, VIKOR
- **Scenario optimization** — recommend optimal probabilities or payoffs for a target alternative
- **Database backend** — multi-user, persistent storage, audit trail
- **Browser test suite** — Playwright integration for end-to-end UI verification
- **Docker deployment** — containerized distribution
- **Localization** — UI text externalization for non-English use

---

## License

No license file is present in this repository. No license has been specified.

---

## Academic Context

This project was developed as a university-level Decision Support System implementation demonstrating integration of classical decision analysis methods (Decision Tree, AHP, TOPSIS) in a modern interactive web application. It is suitable for coursework in operations research, management science, or business analytics.

No institutional endorsement, formal affiliation, or external contributor attribution is implied beyond what appears in the Git history.