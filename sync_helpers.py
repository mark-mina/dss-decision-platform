"""
Pure synchronization helpers for DSS Platform.

These functions contain the actual synchronization logic used by the Streamlit application.
They are pure functions (no side effects on inputs) that return validation results
and the operations to perform. The Streamlit callbacks call these functions and
apply the mutations only on success.

This module has no Streamlit dependencies and can be unit tested directly.
"""

from typing import List, Tuple, Optional


def sync_rename_alternatives(
    dt_alternatives: List[str],
    mcda_alternatives: List[str],
    index: int,
    new_name: str
) -> Tuple[bool, Optional[str], List[str], List[str]]:
    """
    Validate and perform synchronized rename of alternatives.

    Args:
        dt_alternatives: Decision Tree alternatives list
        mcda_alternatives: MCDA/TOPSIS alternatives list
        index: Index of alternative to rename
        new_name: New name for the alternative

    Returns:
        Tuple of (success, error_message, updated_dt_alternatives, updated_mcda_alternatives)
        On success: (True, None, dt_list_with_rename, mcda_list_with_rename)
        On failure: (False, error_message, original_dt_list, original_mcda_list)
    """
    # Validate equal lengths
    if len(dt_alternatives) != len(mcda_alternatives):
        return False, "Alternative list lengths differ; cannot synchronize rename.", dt_alternatives, mcda_alternatives

    # Validate index (including negative indices)
    if index < 0 or index >= len(dt_alternatives):
        return False, "Index out of bounds.", dt_alternatives, mcda_alternatives

    # Create updated copies (pure function - no mutation of inputs)
    dt_updated = dt_alternatives.copy()
    mcda_updated = mcda_alternatives.copy()
    dt_updated[index] = new_name
    mcda_updated[index] = new_name

    return True, None, dt_updated, mcda_updated