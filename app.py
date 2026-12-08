"""Smart Cloud Cost Saver - single-file Streamlit FinOps demo (offline, deterministic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Page config (guarded so importing app.py from pytest / bare mode is safe)
# ---------------------------------------------------------------------------
try:
    st.set_page_config(layout="wide", page_title="Smart Cloud Cost Saver")
except Exception:  # pragma: no cover - e.g. called twice or outside Streamlit runtime
    pass

# ---------------------------------------------------------------------------
# 2. Constants
# ---------------------------------------------------------------------------
REQUIRED_TAGS = ["Owner", "CostCenter", "Environment"]
RESOURCE_TYPES = ["EC2", "EBS", "Elastic IP", "Snapshot"]
WASTE_CATEGORIES = ["Idle EC2", "Unattached EBS", "Unused Elastic IP", "Old Snapshots"]
APPROVAL_STATUSES = ["Pending", "Approved", "Rejected", "Escalated"]
APPLICATIONS = ["Payments", "CRM", "Billing", "Analytics", "Inventory"]

# (token, suggested_owner, confidence, suggested_cost_center, suggested_application)
# Tokens are matched as WHOLE tokens of the resource name after splitting on "-".
OWNERSHIP_RULES = [
    ("payments", "Payments Team", 92, "CC-PAY-1001", "Payments"),
    ("checkout", "Checkout Team", 88, "CC-PAY-1002", "Payments"),
    ("auth", "Identity Team", 85, "CC-SEC-2001", "CRM"),
    ("crm", "CRM Team", 83, "CC-CRM-3001", "CRM"),
    ("billing", "Billing Team", 81, "CC-BIL-4001", "Billing"),
    ("data", "Data Platform Team", 80, "CC-DAT-5001", "Analytics"),
    ("analytics", "Analytics Team", 79, "CC-ANL-5002", "Analytics"),
    ("ml", "ML Platform Team", 78, "CC-ANL-5003", "Analytics"),
    ("inventory", "Inventory Team", 76, "CC-INV-6001", "Inventory"),
    ("web", "Web Frontend Team", 75, "CC-CRM-3002", "CRM"),
]
DEFAULT_OWNER = "Unassigned - Review Needed"
DEFAULT_COST_CENTER = "Unassigned - Review Needed"
DEFAULT_APPLICATION = "Unmapped"
DEFAULT_CONFIDENCE = 20  # < 30

# Confidence % color banding
CONFIDENCE_BAND_THRESHOLDS = {
    "green_above": 90,  # score > 90 -> Green
    "yellow_lower_bound": 70,  # 70 <= score <= 90 -> Yellow
}

# Governance Health Score weights (sum to 100)
HEALTH_SCORE_WEIGHTS = {
    "tag_compliance": 40,
    "missing_owner": 20,
    "pending_approvals": 20,
    "untagged_production": 20,
}

# Documented assumptions for Business Impact's cycle-time estimate
CYCLE_TIME_ASSUMPTIONS = {
    "manual_baseline_days": 10,
    "automated_days": 2,
}

TOTAL_SAVINGS_TARGET_MIN = 24_000.0
TOTAL_SAVINGS_TARGET_MAX = 26_000.0

# Color palette
COLORS = {
    "primary": "#1F77B4",
    "accent": "#FF9900",
    "background": "#F5F7FA",
    "text": "#232F3E",
    "green": "#2E9E5B",
    "yellow": "#E6B800",
    "red": "#D64545",
    "blue": "#3B82F6",
    "gray": "#8892A0",
    "status": {
        "Pending": "#E6B800",
        "Approved": "#2E9E5B",
        "Rejected": "#D64545",
        "Escalated": "#FF9900",
    },
    "category": {
        "Idle EC2": "#3B82F6",
        "Unattached EBS": "#8B5CF6",
        "Unused Elastic IP": "#14B8A6",
        "Old Snapshots": "#F97316",
    },
}

# ---------------------------------------------------------------------------
# 3. Sample data generation
# ---------------------------------------------------------------------------
# team key -> (Owner, CostCenter); cost centers match OWNERSHIP_RULES
_TEAMS = {
    "pay": ("Payments Team", "CC-PAY-1001"),
    "chk": ("Checkout Team", "CC-PAY-1002"),
    "auth": ("Identity Team", "CC-SEC-2001"),
    "crm": ("CRM Team", "CC-CRM-3001"),
    "web": ("Web Frontend Team", "CC-CRM-3002"),
    "bil": ("Billing Team", "CC-BIL-4001"),
    "dat": ("Data Platform Team", "CC-DAT-5001"),
    "anl": ("Analytics Team", "CC-ANL-5002"),
    "ml": ("ML Platform Team", "CC-ANL-5003"),
    "inv": ("Inventory Team", "CC-INV-6001"),
}
_ENVS = {"P": "Production", "S": "Staging", "D": "Development"}

# (name, type, application, team, env, is_idle, gap)
# gap: letters O/C/E blank the Owner/CostCenter/Environment tag; "U" sets Owner to "unknown".
_RESOURCE_SPECS = [
    # --- EC2 (35) ---
    ("ec2-prod-payments-01", "EC2", "Payments", "pay", "P", True, "O"),
    ("ec2-prod-payments-02", "EC2", "Payments", "pay", "P", False, ""),
    ("ec2-prod-checkout-01", "EC2", "Payments", "chk", "P", False, ""),
    ("ec2-stg-checkout-02", "EC2", "Payments", "chk", "S", True, ""),
    ("ec2-prod-auth-01", "EC2", "CRM", "auth", "P", False, "O"),
    ("ec2-prod-crm-01", "EC2", "CRM", "crm", "P", False, ""),
    ("ec2-prod-crm-02", "EC2", "CRM", "crm", "P", True, ""),
    ("ec2-stg-crm-03", "EC2", "CRM", "crm", "S", True, "O"),
    ("ec2-prod-web-01", "EC2", "CRM", "web", "P", False, ""),
    ("ec2-prod-web-02", "EC2", "CRM", "web", "P", False, "OC"),
    ("ec2-dev-web-03", "EC2", "CRM", "web", "D", True, ""),
    ("ec2-prod-billing-01", "EC2", "Billing", "bil", "P", False, ""),
    ("ec2-prod-billing-02", "EC2", "Billing", "bil", "P", True, ""),
    ("ec2-stg-billing-03", "EC2", "Billing", "bil", "S", False, "E"),
    ("ec2-prod-data-01", "EC2", "Analytics", "dat", "P", False, "C"),
    ("ec2-prod-data-02", "EC2", "Analytics", "dat", "P", True, "O"),
    ("ec2-dev-data-03", "EC2", "Analytics", "dat", "D", True, ""),
    ("ec2-prod-analytics-01", "EC2", "Analytics", "anl", "P", False, ""),
    ("ec2-stg-analytics-02", "EC2", "Analytics", "anl", "S", True, ""),
    ("ec2-prod-ml-01", "EC2", "Analytics", "ml", "P", False, "C"),
    ("ec2-dev-ml-02", "EC2", "Analytics", "ml", "D", True, ""),
    ("ec2-prod-inventory-01", "EC2", "Inventory", "inv", "P", False, ""),
    ("ec2-prod-inventory-02", "EC2", "Inventory", "inv", "P", True, "U"),
    ("ec2-stg-inventory-03", "EC2", "Inventory", "inv", "S", False, ""),
    ("ec2-prod-payments-03", "EC2", "Payments", "pay", "P", True, ""),
    ("ec2-dev-payments-04", "EC2", "Payments", "pay", "D", False, ""),
    ("ec2-prod-crm-04", "EC2", "CRM", "crm", "P", False, "OCE"),
    ("ec2-prod-billing-04", "EC2", "Billing", "bil", "P", False, "OCE"),
    ("ec2-prod-analytics-03", "EC2", "Analytics", "anl", "P", True, ""),
    ("ec2-dev-auth-02", "EC2", "CRM", "auth", "D", False, "C"),
    ("ec2-stg-web-04", "EC2", "CRM", "web", "S", False, ""),
    ("ec2-prod-data-04", "EC2", "Analytics", "dat", "P", False, "E"),
    ("ec2-dev-inventory-04", "EC2", "Inventory", "inv", "D", True, "O"),
    ("ec2-prod-checkout-03", "EC2", "Payments", "chk", "P", True, ""),
    ("ec2-stg-ml-03", "EC2", "Analytics", "ml", "S", True, ""),
    # --- EBS (30) ---
    ("ebs-vol-payments-01", "EBS", "Payments", "pay", "P", False, ""),
    ("ebs-vol-payments-02", "EBS", "Payments", "pay", "P", False, "C"),
    ("ebs-vol-checkout-03", "EBS", "Payments", "chk", "P", False, ""),
    ("ebs-vol-auth-04", "EBS", "CRM", "auth", "S", False, ""),
    ("ebs-vol-crm-05", "EBS", "CRM", "crm", "P", False, "E"),
    ("ebs-vol-crm-06", "EBS", "CRM", "crm", "D", False, "O"),
    ("ebs-vol-web-07", "EBS", "CRM", "web", "P", False, ""),
    ("ebs-vol-billing-07", "EBS", "Billing", "bil", "P", False, ""),
    ("ebs-vol-billing-08", "EBS", "Billing", "bil", "P", False, "OCE"),
    ("ebs-vol-billing-09", "EBS", "Billing", "bil", "S", False, ""),
    ("ebs-vol-data-10", "EBS", "Analytics", "dat", "P", False, "O"),
    ("ebs-vol-data-11", "EBS", "Analytics", "dat", "D", False, "E"),
    ("ebs-vol-analytics-12", "EBS", "Analytics", "anl", "P", False, ""),
    ("ebs-vol-analytics-13", "EBS", "Analytics", "anl", "S", False, "C"),
    ("ebs-vol-ml-14", "EBS", "Analytics", "ml", "P", False, ""),
    ("ebs-vol-ml-15", "EBS", "Analytics", "ml", "D", False, ""),
    ("ebs-vol-inventory-16", "EBS", "Inventory", "inv", "P", False, ""),
    ("ebs-vol-inventory-17", "EBS", "Inventory", "inv", "P", False, "U"),
    ("ebs-vol-inventory-18", "EBS", "Inventory", "inv", "S", False, ""),
    ("ebs-vol-payments-19", "EBS", "Payments", "pay", "D", False, ""),
    ("ebs-vol-checkout-20", "EBS", "Payments", "chk", "S", False, "O"),
    ("ebs-vol-web-21", "EBS", "CRM", "web", "D", False, ""),
    ("ebs-vol-auth-22", "EBS", "CRM", "auth", "P", False, ""),
    ("ebs-vol-crm-23", "EBS", "CRM", "crm", "S", False, ""),
    ("ebs-vol-data-24", "EBS", "Analytics", "dat", "P", False, "OC"),
    ("ebs-vol-analytics-25", "EBS", "Analytics", "anl", "P", False, ""),
    ("ebs-vol-billing-26", "EBS", "Billing", "bil", "D", False, ""),
    ("ebs-vol-ml-27", "EBS", "Analytics", "ml", "S", False, ""),
    ("ebs-vol-inventory-28", "EBS", "Inventory", "inv", "D", False, ""),
    ("ebs-vol-payments-29", "EBS", "Payments", "pay", "P", False, ""),
    # --- Elastic IP (15) ---
    ("eip-payments-01", "Elastic IP", "Payments", "pay", "P", False, ""),
    ("eip-checkout-02", "Elastic IP", "Payments", "chk", "P", False, ""),
    ("eip-auth-03", "Elastic IP", "CRM", "auth", "P", False, "O"),
    ("eip-crm-04", "Elastic IP", "CRM", "crm", "P", False, "C"),
    ("eip-web-05", "Elastic IP", "CRM", "web", "S", False, ""),
    ("eip-billing-06", "Elastic IP", "Billing", "bil", "P", False, "C"),
    ("eip-billing-07", "Elastic IP", "Billing", "bil", "D", False, ""),
    ("eip-data-08", "Elastic IP", "Analytics", "dat", "P", False, ""),
    ("eip-analytics-03", "Elastic IP", "Analytics", "anl", "P", False, ""),
    ("eip-analytics-09", "Elastic IP", "Analytics", "anl", "S", False, "E"),
    ("eip-ml-10", "Elastic IP", "Analytics", "ml", "D", False, ""),
    ("eip-inventory-11", "Elastic IP", "Inventory", "inv", "P", False, ""),
    ("eip-inventory-12", "Elastic IP", "Inventory", "inv", "S", False, "U"),
    ("eip-crm-13", "Elastic IP", "CRM", "crm", "D", False, ""),
    ("eip-payments-14", "Elastic IP", "Payments", "pay", "S", False, ""),
    # --- Snapshots (20) ---
    ("snap-payments-2023-03", "Snapshot", "Payments", "pay", "P", False, ""),
    ("snap-checkout-2023-06", "Snapshot", "Payments", "chk", "P", False, "C"),
    ("snap-auth-2023-02", "Snapshot", "CRM", "auth", "S", False, ""),
    ("snap-crm-2023-04", "Snapshot", "CRM", "crm", "P", False, ""),
    ("snap-crm-2022-11", "Snapshot", "CRM", "crm", "D", False, "O"),
    ("snap-web-2023-01", "Snapshot", "CRM", "web", "S", False, ""),
    ("snap-billing-2023-05", "Snapshot", "Billing", "bil", "P", False, ""),
    ("snap-billing-2022-12", "Snapshot", "Billing", "bil", "P", False, "OCE"),
    ("snap-data-2023-02", "Snapshot", "Analytics", "dat", "P", False, ""),
    ("snap-data-2022-10", "Snapshot", "Analytics", "dat", "D", False, "E"),
    ("snap-analytics-2023-07", "Snapshot", "Analytics", "anl", "P", False, ""),
    ("snap-analytics-2022-09", "Snapshot", "Analytics", "anl", "S", False, ""),
    ("snap-ml-2023-03", "Snapshot", "Analytics", "ml", "D", False, ""),
    ("snap-ml-2023-08", "Snapshot", "Analytics", "ml", "P", False, "C"),
    ("snap-inventory-2023-01", "Snapshot", "Inventory", "inv", "P", False, ""),
    ("snap-inventory-2022-08", "Snapshot", "Inventory", "inv", "S", False, "O"),
    ("snap-inventory-2023-04", "Snapshot", "Inventory", "inv", "D", False, ""),
    ("snap-payments-2022-12", "Snapshot", "Payments", "pay", "D", False, ""),
    ("snap-checkout-2023-02", "Snapshot", "Payments", "chk", "S", False, ""),
    ("snap-web-2022-10", "Snapshot", "CRM", "web", "P", False, ""),
]

_ID_PREFIX = {"EC2": "i", "EBS": "vol", "Elastic IP": "eipalloc", "Snapshot": "snap"}
# (low, high) monthly cost range per type; idle EC2 is drawn from a higher range
_COST_RANGES = {
    "EC2": (300.0, 1500.0),
    "EC2-idle": (1400.0, 2500.0),
    "EBS": (40.0, 600.0),
    "Elastic IP": (3.6, 40.0),
    "Snapshot": (20.0, 400.0),
}


@st.cache_data
def generate_resources() -> pd.DataFrame:
    """Deterministic 100-row AWS-style Resource table (seeded with default_rng(42))."""
    rng = np.random.default_rng(42)
    rows = []
    for idx, (name, rtype, app, team, env, idle, gap) in enumerate(_RESOURCE_SPECS):
        owner, cost_center = _TEAMS[team]
        environment = _ENVS[env]
        if "U" in gap:
            owner = "unknown"
        if "O" in gap:
            owner = ""
        if "C" in gap:
            cost_center = ""
        if "E" in gap:
            environment = ""
        low, high = _COST_RANGES["EC2-idle" if (rtype == "EC2" and idle) else rtype]
        cost = round(float(rng.uniform(low, high)), 2)
        rows.append(
            {
                "resource_id": f"{_ID_PREFIX[rtype]}-{0x1A2B00 + idx * 37:08x}",
                "resource_name": name,
                "resource_type": rtype,
                "monthly_cost": cost,
                "Application": app,
                "Owner": owner,
                "CostCenter": cost_center,
                "Environment": environment,
                "is_idle": bool(idle),
            }
        )
    return pd.DataFrame(rows)


# Fixed literal resource-name lists for the non-idle waste categories
# (each name appears in exactly one list, so each resource has at most one category).
_UNATTACHED_EBS_NAMES = [
    "ebs-vol-payments-01", "ebs-vol-payments-02", "ebs-vol-checkout-03",
    "ebs-vol-crm-05", "ebs-vol-billing-08", "ebs-vol-data-10",
    "ebs-vol-analytics-12", "ebs-vol-ml-14", "ebs-vol-inventory-17",
    "ebs-vol-web-21",
]
_UNUSED_EIP_NAMES = [
    "eip-payments-01", "eip-auth-03", "eip-crm-04", "eip-billing-06",
    "eip-data-08", "eip-analytics-09", "eip-ml-10", "eip-inventory-12",
]
_OLD_SNAPSHOT_NAMES = [
    "snap-payments-2023-03", "snap-checkout-2023-06", "snap-auth-2023-02",
    "snap-crm-2022-11", "snap-billing-2022-12", "snap-data-2022-10",
    "snap-analytics-2022-09", "snap-inventory-2022-08", "snap-web-2022-10",
    "snap-payments-2022-12",
]
# Per-category savings fractions, cycled by row position (deterministic).
_WASTE_FRACTIONS = {
    "Unattached EBS": [0.9, 0.95, 1.0],
    "Unused Elastic IP": [1.0],
    "Old Snapshots": [0.5, 0.6, 0.75, 0.9, 1.0],
}
_REALIZED_FRACTIONS = [0.6, 0.7, 0.8, 0.9, 1.0]
# Exact grand total; lies inside [TOTAL_SAVINGS_TARGET_MIN, TOTAL_SAVINGS_TARGET_MAX].
TOTAL_SAVINGS_TARGET = 25_000.0


@st.cache_data
def generate_waste_items(resources: pd.DataFrame) -> pd.DataFrame:
    """Build the Waste_Item table; total potential_savings is exactly 25,000.00.

    Idle EC2 rows come from resources flagged is_idle; EBS/EIP/Snapshot rows come
    from fixed name lists with fixed per-category savings fractions. The Idle EC2
    savings are then scaled by one factor (needed_idle_total / idle_cost_sum, which
    is < 1 for this dataset) so the grand total hits TOTAL_SAVINGS_TARGET; each
    row is rounded to cents and the rounding remainder goes on the largest Idle
    EC2 row. Fallback: if the factor would exceed 1 (idle costs too small), idle
    savings are capped at their monthly_cost and the non-idle savings are scaled
    up uniformly (capped at monthly_cost) to make up the difference.
    """
    target = TOTAL_SAVINGS_TARGET
    idle = resources[(resources["resource_type"] == "EC2") & (resources["is_idle"] == True)]  # noqa: E712
    idle_rows = [(r, "Idle EC2") for _, r in idle.iterrows()]
    other_rows = []
    for category, names in (
        ("Unattached EBS", _UNATTACHED_EBS_NAMES),
        ("Unused Elastic IP", _UNUSED_EIP_NAMES),
        ("Old Snapshots", _OLD_SNAPSHOT_NAMES),
    ):
        by_name = resources.set_index("resource_name")
        fracs = _WASTE_FRACTIONS[category]
        pos = 0
        for name in names:
            if name in by_name.index:
                row = by_name.loc[name].copy()
                row["resource_name"] = name
                other_rows.append((row, category, fracs[pos % len(fracs)]))
                pos += 1

    idle_costs = np.array([float(r["monthly_cost"]) for r, _ in idle_rows])
    other_costs = np.array([float(r["monthly_cost"]) for r, _, _ in other_rows])
    other_raw = np.array([c * f for c, (_, _, f) in zip(other_costs, other_rows)])
    other_sum = float(other_raw.sum())
    idle_cost_sum = float(idle_costs.sum())

    idle_needed = target - other_sum
    if idle_cost_sum > 0 and 0 < idle_needed <= idle_cost_sum:
        factor = idle_needed / idle_cost_sum  # 0 < factor <= 1
        idle_sav = np.round(idle_costs * factor, 2)
        other_sav = np.round(other_raw, 2)
        remainder = round(target - float(idle_sav.sum() + other_sav.sum()), 2)
        if len(idle_sav):
            big = int(np.argmax(idle_costs))
            idle_sav[big] = round(idle_sav[big] + remainder, 2)
        idle_sav = np.minimum(idle_sav, np.round(idle_costs, 2))
    else:
        # Fallback: idle savings capped at monthly_cost; scale non-idle up (capped).
        idle_sav = np.round(idle_costs, 2)
        scale = (target - float(idle_sav.sum())) / other_sum if other_sum > 0 else 1.0
        other_sav = np.round(np.minimum(other_raw * max(scale, 0.0), other_costs), 2)
        remainder = round(target - float(idle_sav.sum() + other_sav.sum()), 2)
        if len(other_sav):
            big = int(np.argmax(other_costs - other_sav))
            other_sav[big] = round(min(other_sav[big] + remainder, other_costs[big]), 2)

    records = []
    for (r, cat), sav in zip(idle_rows, idle_sav):
        records.append((r, cat, float(sav)))
    for (r, cat, _), sav in zip(other_rows, other_sav):
        records.append((r, cat, float(sav)))

    out = []
    for i, (r, cat, sav) in enumerate(records):
        realized = round(sav * _REALIZED_FRACTIONS[i % len(_REALIZED_FRACTIONS)], 2)
        out.append(
            {
                "resource_id": r["resource_id"],
                "resource_name": r["resource_name"],
                "resource_type": r["resource_type"],
                "Application": r["Application"],
                "monthly_cost": float(r["monthly_cost"]),
                "waste_category": cat,
                "potential_savings": sav,
                "realized_savings": min(realized, sav),
            }
        )
    return pd.DataFrame(
        out,
        columns=[
            "resource_id", "resource_name", "resource_type", "Application",
            "monthly_cost", "waste_category", "potential_savings", "realized_savings",
        ],
    )


@st.cache_data
def generate_trend_history() -> pd.DataFrame:
    """Fixed 6-row savings history, oldest first (Req 10.7, 1.10).

    The last row is a placeholder for the current month; build_trend_series()
    overwrites it with live values. Realized never exceeds approved.
    """
    rows = [
        ("Jan", 31000.00, 2000.00, 800.00),
        ("Feb", 29500.00, 5000.00, 2200.00),
        ("Mar", 28000.00, 8500.00, 4300.00),
        ("Apr", 27000.00, 12000.00, 7000.00),
        ("May", 26000.00, 15500.00, 10200.00),
        ("Jun", 25000.00, 18000.00, 13000.00),
    ]
    return pd.DataFrame(
        rows,
        columns=["month_label", "potential_savings", "approved_savings", "realized_savings"],
    )


# ---------------------------------------------------------------------------
# 4. Domain logic (pure functions, no Streamlit calls)
# ---------------------------------------------------------------------------
_BREAKDOWN_COLUMNS = ["group_value", "tag_compliance_pct", "resource_count"]
_NONCOMPLIANT_COLUMNS = [
    "resource_name", "resource_type", "Application", "Environment", "missing_tags",
]
_BREAKDOWN_GROUPS = ["Application", "Environment", "CostCenter"]


def _is_blank(value) -> bool:
    """True for None/NaN/empty/whitespace-only values."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def missing_required_tags(row) -> list[str]:
    """Subset of REQUIRED_TAGS (in order) that are missing for this resource row.

    A tag is missing when it is None/NaN/empty/whitespace. Owner is also treated
    as missing when its value is "unknown" (case-insensitive).
    """
    missing = []
    for tag in REQUIRED_TAGS:
        value = row.get(tag) if hasattr(row, "get") else None
        if _is_blank(value):
            missing.append(tag)
        elif tag == "Owner" and str(value).strip().lower() == "unknown":
            missing.append(tag)
    return missing


def tag_compliance_pct(resources: pd.DataFrame) -> float:
    """100 * compliant / total; 100.0 for an empty table. Single shared definition."""
    total = len(resources)
    if total == 0:
        return 100.0
    compliant = sum(
        1 for _, row in resources.iterrows() if not missing_required_tags(row)
    )
    return 100.0 * compliant / total


def compute_tag_governance(resources: pd.DataFrame) -> dict:
    """Missing-tag counts, overall compliance %, and the non-compliant resource table."""
    missing_owner = 0
    missing_cost_center = 0
    missing_environment = 0
    records = []
    for _, row in resources.iterrows():
        missing = missing_required_tags(row)
        if not missing:
            continue
        if "Owner" in missing:
            missing_owner += 1
        if "CostCenter" in missing:
            missing_cost_center += 1
        if "Environment" in missing:
            missing_environment += 1
        records.append(
            {
                "resource_name": row.get("resource_name"),
                "resource_type": row.get("resource_type"),
                "Application": row.get("Application"),
                "Environment": row.get("Environment"),
                "missing_tags": ", ".join(missing),
            }
        )
    return {
        "missing_owner": missing_owner,
        "missing_cost_center": missing_cost_center,
        "missing_environment": missing_environment,
        "tag_compliance_pct": tag_compliance_pct(resources),
        "noncompliant_table": pd.DataFrame(records, columns=_NONCOMPLIANT_COLUMNS),
    }


def compute_compliance_breakdown(resources: pd.DataFrame, group_by: str) -> pd.DataFrame:
    """Per-group tag compliance for group_by in Application/Environment/CostCenter.

    Empty/NaN group values are labeled "Unassigned". Sorted by tag_compliance_pct
    ascending, then group_value.
    """
    if group_by not in _BREAKDOWN_GROUPS:
        raise ValueError(f"group_by must be one of {_BREAKDOWN_GROUPS}, got {group_by!r}")
    if len(resources) == 0:
        return pd.DataFrame(columns=_BREAKDOWN_COLUMNS)

    labels = resources[group_by].map(
        lambda v: "Unassigned" if _is_blank(v) else str(v).strip()
    )
    records = []
    for label in sorted(labels.unique()):
        subset = resources[labels == label]
        records.append(
            {
                "group_value": label,
                "tag_compliance_pct": tag_compliance_pct(subset),
                "resource_count": int(len(subset)),
            }
        )
    out = pd.DataFrame(records, columns=_BREAKDOWN_COLUMNS)
    return out.sort_values(
        ["tag_compliance_pct", "group_value"], kind="mergesort"
    ).reset_index(drop=True)


def filter_waste_items(waste_items: pd.DataFrame, categories) -> pd.DataFrame:
    """Rows whose waste_category is in `categories`; all rows if categories is empty/None."""
    if not categories:
        return waste_items.copy()
    return waste_items[waste_items["waste_category"].isin(list(categories))].copy()


def _status_of(approval_status: dict, resource_id) -> str:
    """Approval status for a resource id; missing ids default to Pending."""
    return approval_status.get(resource_id, "Pending")


def compute_savings(waste_items: pd.DataFrame, approval_status: dict) -> dict:
    """Savings totals by approval status (Req 10.2-10.5).

    potential = sum(potential_savings) for Pending/Escalated items;
    approved  = sum(potential_savings) for Approved items;
    realized  = sum(realized_savings) for Approved items.
    Ids missing from approval_status count as Pending.
    """
    potential = 0.0
    approved = 0.0
    realized = 0.0
    for _, row in waste_items.iterrows():
        status = _status_of(approval_status, row["resource_id"])
        if status in ("Pending", "Escalated"):
            potential += float(row["potential_savings"])
        elif status == "Approved":
            approved += float(row["potential_savings"])
            realized += float(row["realized_savings"])
    return {
        "potential_savings": round(potential, 2),
        "approved_savings": round(approved, 2),
        "realized_savings": round(realized, 2),
    }


def build_comparison_chart_data(waste_items: pd.DataFrame, approval_status: dict) -> dict:
    """Label -> value mapping for the Potential/Approved/Realized comparison chart."""
    s = compute_savings(waste_items, approval_status)
    return {
        "Potential": s["potential_savings"],
        "Approved": s["approved_savings"],
        "Realized": s["realized_savings"],
    }


def build_trend_series(
    trend_history: pd.DataFrame, waste_items: pd.DataFrame, approval_status: dict
) -> pd.DataFrame:
    """Copy of trend_history whose last row holds the live compute_savings values."""
    out = trend_history.copy().reset_index(drop=True)
    if len(out) == 0:
        return out
    s = compute_savings(waste_items, approval_status)
    last = len(out) - 1
    for col in ("potential_savings", "approved_savings", "realized_savings"):
        out.loc[last, col] = s[col]
    return out


# ---------------------------------------------------------------------------
# 5. Session state management
# ---------------------------------------------------------------------------
# new_status -> statuses it may be reached from
_ALLOWED_TRANSITIONS = {
    "Approved": ("Pending", "Escalated"),
    "Rejected": ("Pending", "Escalated"),
    "Escalated": ("Pending",),
}
_ACTION_TARGETS = [("Approve", "Approved"), ("Reject", "Rejected"), ("Escalate", "Escalated")]


def init_session_state(waste_items: pd.DataFrame, state=None) -> None:
    """On first run only, set approval_status to {resource_id: "Pending"} (Req 9.1)."""
    if state is None:
        state = st.session_state
    if "approval_status" not in state:
        state["approval_status"] = {
            rid: "Pending" for rid in waste_items["resource_id"].tolist()
        }


def allowed_actions(status: str) -> list[str]:
    """Action labels ("Approve", "Reject", "Escalate") valid for the given status."""
    return [
        label
        for label, target in _ACTION_TARGETS
        if status in _ALLOWED_TRANSITIONS[target]
    ]


def set_status(resource_id: str, new_status: str, state=None) -> bool:
    """Apply a status transition; return True if applied, False if ignored (Req 9.4-9.6)."""
    if state is None:
        state = st.session_state
    if new_status not in APPROVAL_STATUSES:
        return False
    statuses = state.get("approval_status") if hasattr(state, "get") else None
    if not statuses or resource_id not in statuses:
        return False
    if statuses[resource_id] not in _ALLOWED_TRANSITIONS.get(new_status, ()):
        return False
    statuses[resource_id] = new_status
    return True


# ---------------------------------------------------------------------------
# Ownership recommender (Req 8)
# ---------------------------------------------------------------------------
_RECOMMENDATION_COLUMNS = [
    "Resource Name",
    "Suggested Owner",
    "Confidence %",
    "Suggested Cost Center",
    "Suggested Application",
]


def recommend_owner(resource_name) -> tuple[str, int, str, str]:
    """(owner, confidence, cost_center, application) from the first OWNERSHIP_RULES
    entry whose token is a whole "-"-separated, lowercased token of resource_name.

    None / non-str / unmatched names yield the DEFAULT_* values.
    """
    default = (DEFAULT_OWNER, DEFAULT_CONFIDENCE, DEFAULT_COST_CENTER, DEFAULT_APPLICATION)
    if not isinstance(resource_name, str):
        return default
    tokens = {t.strip().lower() for t in resource_name.split("-")}
    for rule_token, owner, confidence, cost_center, application in OWNERSHIP_RULES:
        if rule_token in tokens:
            return owner, confidence, cost_center, application
    return default


def confidence_band(score) -> str:
    """Green if score > 90; Yellow if 70 <= score <= 90; otherwise Red."""
    if score > CONFIDENCE_BAND_THRESHOLDS["green_above"]:
        return "Green"
    if score >= CONFIDENCE_BAND_THRESHOLDS["yellow_lower_bound"]:
        return "Yellow"
    return "Red"


def build_recommendations(resources: pd.DataFrame) -> pd.DataFrame:
    """One recommendation row per Untagged_Resource (missing_required_tags non-empty).

    Sorted by Confidence % descending, then Resource Name ascending.
    """
    records = []
    for _, row in resources.iterrows():
        if not missing_required_tags(row):
            continue
        name = row.get("resource_name")
        owner, confidence, cost_center, application = recommend_owner(name)
        records.append(
            {
                "Resource Name": name,
                "Suggested Owner": owner,
                "Confidence %": int(confidence),
                "Suggested Cost Center": cost_center,
                "Suggested Application": application,
            }
        )
    out = pd.DataFrame(records, columns=_RECOMMENDATION_COLUMNS)
    if len(out) == 0:
        return out
    out["Confidence %"] = out["Confidence %"].astype(int)
    out = out.assign(_neg_conf=-out["Confidence %"]).sort_values(
        ["_neg_conf", "Resource Name"], kind="mergesort"
    )
    return out.drop(columns="_neg_conf").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dashboard KPIs, Health Score, Business Impact, AI Summary
# ---------------------------------------------------------------------------
AI_SUMMARY_TEMPLATE = (
    "Total savings identified: ${total_savings_identified:,.0f}/month "
    "(${potential_monthly_savings:,.0f} potential + ${approved_savings:,.0f} approved). "
    "Tagging gaps: {missing_required_tags_count} resources are missing a required tag, "
    "including {missing_owner_count} missing an owner tag. "
    "Approval bottleneck: {pending_count} pending approval{pending_plural} worth "
    "${pending_dollar_value:,.0f}, with {escalated_count} item{escalated_plural} escalated. "
    "Priority recommendations: focus tag remediation on {priority_app_1} and "
    "{priority_app_2}; the largest untapped waste category is {top_waste_category}."
)


def _count_status(approval_status: dict, status: str) -> int:
    """Number of entries in approval_status with the given status."""
    return sum(1 for s in approval_status.values() if s == status)


def compute_dashboard_kpis(
    resources: pd.DataFrame, waste_items: pd.DataFrame, approval_status: dict
) -> dict:
    """Dashboard KPI values (Req 2.1-2.5); compliance uses the shared helper."""
    potential = compute_savings(waste_items, approval_status)["potential_savings"]
    return {
        "resources_analyzed": int(len(resources)),
        "potential_monthly_savings": potential,
        "potential_annual_savings": potential * 12,
        "tag_compliance_pct": tag_compliance_pct(resources),
        "pending_approvals": _count_status(approval_status, "Pending"),
    }


def compute_health_score(
    resources: pd.DataFrame, waste_items: pd.DataFrame, approval_status: dict
) -> int:
    """Governance Health Score, 40/20/20/20 weighted, clamped to 0..100 (Req 3.2-3.5)."""
    total = len(resources)
    compliance_pct = tag_compliance_pct(resources)

    missing_owner_count = 0
    untagged_prod_count = 0
    for _, row in resources.iterrows():
        missing = missing_required_tags(row)
        if "Owner" in missing:
            missing_owner_count += 1
        if missing and row.get("Environment") == "Production":
            untagged_prod_count += 1
    missing_owner_ratio = missing_owner_count / total if total else 0.0
    untagged_prod_ratio = untagged_prod_count / total if total else 0.0

    pending_count = _count_status(approval_status, "Pending")
    total_approval_items = len(approval_status)
    pending_ratio = pending_count / total_approval_items if total_approval_items else 0.0

    score = (
        HEALTH_SCORE_WEIGHTS["tag_compliance"] * (compliance_pct / 100.0)
        + HEALTH_SCORE_WEIGHTS["missing_owner"] * (1 - missing_owner_ratio)
        + HEALTH_SCORE_WEIGHTS["pending_approvals"] * (1 - pending_ratio)
        + HEALTH_SCORE_WEIGHTS["untagged_production"] * (1 - untagged_prod_ratio)
    )
    return int(max(0, min(100, round(score))))


def _top_waste_category(waste_items: pd.DataFrame) -> tuple:
    """(category, summed potential_savings) with the largest sum over all items.

    Ties broken alphabetically; ("N/A", 0.0) when there are no waste items.
    """
    sums: dict = {}
    for _, row in waste_items.iterrows():
        cat = row["waste_category"]
        sums[cat] = sums.get(cat, 0.0) + float(row["potential_savings"])
    if not sums:
        return "N/A", 0.0
    best = sorted(sums.items(), key=lambda kv: (-round(kv[1], 2), str(kv[0])))[0]
    return best[0], round(best[1], 2)


def compute_business_impact(
    resources: pd.DataFrame, waste_items: pd.DataFrame, approval_status: dict
) -> dict:
    """Business impact figures (Req 11.2-11.6)."""
    top_category, top_amount = _top_waste_category(waste_items)

    breakdown = compute_compliance_breakdown(resources, "Application")
    if len(breakdown) == 0:
        worst_app, worst_pct = "N/A", 0.0
    else:
        ordered = sorted(
            zip(breakdown["group_value"], breakdown["tag_compliance_pct"]),
            key=lambda gp: (float(gp[1]), str(gp[0])),
        )
        worst_app, worst_pct = str(ordered[0][0]), float(ordered[0][1])

    manual = CYCLE_TIME_ASSUMPTIONS["manual_baseline_days"]
    automated = CYCLE_TIME_ASSUMPTIONS["automated_days"]
    improvement = (manual - automated) / manual * 100 if manual else 0.0
    potential = compute_savings(waste_items, approval_status)["potential_savings"]
    return {
        "top_opportunity_category": top_category,
        "top_opportunity_amount": top_amount,
        "most_noncompliant_application": worst_app,
        "most_noncompliant_pct": worst_pct,
        "cycle_improvement_pct": improvement,
        "manual_baseline_days": manual,
        "automated_days": automated,
        "estimated_annual_savings": potential * 12,
    }


def generate_ai_summary(
    resources: pd.DataFrame, waste_items: pd.DataFrame, approval_status: dict
) -> str:
    """Template-based executive summary computed fresh from the live inputs (Req 4.2-4.9)."""
    savings = compute_savings(waste_items, approval_status)

    missing_count = 0
    missing_owner_count = 0
    app_counts: dict = {}
    for _, row in resources.iterrows():
        missing = missing_required_tags(row)
        if not missing:
            continue
        missing_count += 1
        if "Owner" in missing:
            missing_owner_count += 1
        app = row.get("Application")
        app = "Unassigned" if _is_blank(app) else str(app).strip()
        app_counts[app] = app_counts.get(app, 0) + 1
    ranked = [a for a, _ in sorted(app_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    priority_app_1 = ranked[0] if len(ranked) >= 1 else "no application"
    priority_app_2 = ranked[1] if len(ranked) >= 2 else "no other application"

    pending_count = _count_status(approval_status, "Pending")
    escalated_count = _count_status(approval_status, "Escalated")
    pending_value = 0.0
    for _, row in waste_items.iterrows():
        if _status_of(approval_status, row["resource_id"]) == "Pending":
            pending_value += float(row["potential_savings"])

    top_category, _ = _top_waste_category(waste_items)

    return AI_SUMMARY_TEMPLATE.format(
        total_savings_identified=savings["potential_savings"] + savings["approved_savings"],
        potential_monthly_savings=savings["potential_savings"],
        approved_savings=savings["approved_savings"],
        missing_required_tags_count=missing_count,
        missing_owner_count=missing_owner_count,
        pending_count=pending_count,
        pending_plural="" if pending_count == 1 else "s",
        pending_dollar_value=pending_value,
        escalated_count=escalated_count,
        escalated_plural="" if escalated_count == 1 else "s",
        priority_app_1=priority_app_1,
        priority_app_2=priority_app_2,
        top_waste_category=top_category,
    )


# ---------------------------------------------------------------------------
# 5. UI
# ---------------------------------------------------------------------------
import html as _html

VIEWS = [
    "Executive Dashboard",
    "Cloud Waste Detection",
    "Tag Governance",
    "Ownership Intelligence",
    "Approval Workflow",
    "Savings Realization",
]


def inject_custom_css() -> None:
    """Inject the modern AWS-style (navy + orange) theme."""
    navy = COLORS["text"]
    orange = COLORS["accent"]
    css = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.hero {
    background: linear-gradient(135deg, NAVY 0%, #37475A 60%, ORANGE 160%);
    border-radius: 16px; padding: 28px 32px; margin-bottom: 22px;
    box-shadow: 0 6px 18px rgba(35,47,62,0.25);
}
.hero h1 {color: #FFFFFF; margin: 0; font-size: 2rem; font-weight: 700;}
.hero p {color: #D5DBE3; margin: 6px 0 0 0; font-size: 1rem;}
.kpi-card {
    background: #FFFFFF; border-radius: 12px; padding: 16px 18px;
    box-shadow: 0 2px 10px rgba(35,47,62,0.12);
    border-left: 6px solid ORANGE; margin-bottom: 12px; min-height: 108px;
}
.kpi-label {color: #6B7685; font-size: 0.78rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.04em;}
.kpi-value {color: NAVY; font-size: 1.8rem; font-weight: 700; line-height: 1.25;}
.kpi-sub {color: #8892A0; font-size: 0.78rem; margin-top: 2px;}
.section-header {
    color: NAVY; font-size: 1.25rem; font-weight: 700;
    border-bottom: 3px solid ORANGE; display: inline-block;
    padding-bottom: 3px; margin: 18px 0 12px 0;
}
.badge {
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    color: #FFFFFF; font-size: 0.75rem; font-weight: 600;
}
.ai-card {
    background: linear-gradient(135deg, #FFF8EC 0%, #FFFFFF 100%);
    border-radius: 12px; padding: 18px 20px;
    border: 1px solid #FFD699; border-left: 6px solid ORANGE;
    box-shadow: 0 2px 10px rgba(35,47,62,0.10);
}
.ai-card .ai-title {color: NAVY; font-weight: 700; font-size: 1.05rem; margin-bottom: 8px;}
.ai-card .ai-body {color: #2B3643; font-size: 0.95rem; line-height: 1.55;}
.ai-card .ai-tag {color: #8892A0; font-size: 0.75rem; margin-top: 10px;}
[data-testid="stSidebar"] {background: NAVY;}
[data-testid="stSidebar"] * {color: #E8ECF1;}
.sidebar-title {font-size: 1.4rem; font-weight: 700; color: #FFFFFF;}
.sidebar-stat {
    background: rgba(255,255,255,0.08); border-radius: 10px;
    padding: 8px 12px; margin-bottom: 8px;
}
.sidebar-stat b {color: ORANGE; font-size: 1.15rem;}
</style>
"""
    css = css.replace("NAVY", navy).replace("ORANGE", orange)
    st.markdown(css, unsafe_allow_html=True)


def _fmt_money(x) -> str:
    """Format a number as whole dollars, e.g. 12345 -> "$12,345"."""
    try:
        return "${:,.0f}".format(float(x))
    except (TypeError, ValueError):
        return "$0"


def kpi_card(label, value, sub=None, color=None) -> None:
    """Render an HTML KPI card (accent left border, optional sub-caption)."""
    border = color or COLORS["accent"]
    sub_html = (
        '<div class="kpi-sub">' + _html.escape(str(sub)) + "</div>" if sub else ""
    )
    card = (
        '<div class="kpi-card" style="border-left-color:' + border + ';">'
        '<div class="kpi-label">' + _html.escape(str(label)) + "</div>"
        '<div class="kpi-value">' + _html.escape(str(value)) + "</div>"
        + sub_html
        + "</div>"
    )
    st.markdown(card, unsafe_allow_html=True)


def badge(text, color) -> str:
    """HTML span rendering a colored pill."""
    return (
        '<span class="badge" style="background:' + str(color) + ';">'
        + _html.escape(str(text))
        + "</span>"
    )


def status_badge(status) -> str:
    """Badge colored by approval status."""
    return badge(status, COLORS["status"].get(status, COLORS["gray"]))


def category_badge(category) -> str:
    """Badge colored by waste category."""
    return badge(category, COLORS["category"].get(category, COLORS["gray"]))


def section_header(text) -> None:
    """Render a styled section header."""
    st.markdown(
        '<div class="section-header">' + _html.escape(str(text)) + "</div>",
        unsafe_allow_html=True,
    )


def render_header(title, subtitle) -> None:
    """Render the gradient hero header."""
    st.markdown(
        '<div class="hero"><h1>' + _html.escape(str(title)) + "</h1><p>"
        + _html.escape(str(subtitle)) + "</p></div>",
        unsafe_allow_html=True,
    )


def _style_fig(fig, title=None):
    """Apply transparent background, title font and tight margins to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, font=dict(size=16, color=COLORS["text"])) if title else None,
        margin=dict(l=20, r=20, t=50 if title else 20, b=20),
        font=dict(color=COLORS["text"]),
    )
    return fig


def load_data():
    """Return (resources, waste_items, trend_history) from the cached generators."""
    resources = generate_resources()
    waste_items = generate_waste_items(resources)
    trend_history = generate_trend_history()
    return resources, waste_items, trend_history


def _health_factors(resources, approval_status) -> list:
    """(label, value-text) captions for the four Health Score factors."""
    total = len(resources)
    owner_missing = 0
    prod_untagged = 0
    for _, row in resources.iterrows():
        missing = missing_required_tags(row)
        if "Owner" in missing:
            owner_missing += 1
        if missing and row.get("Environment") == "Production":
            prod_untagged += 1
    n_items = len(approval_status)
    pending = _count_status(approval_status, "Pending")
    pend_pct = (100.0 * pending / n_items) if n_items else 0.0
    own_pct = (100.0 * owner_missing / total) if total else 0.0
    return [
        ("Tag compliance", "{:.1f}%".format(tag_compliance_pct(resources))),
        ("Missing owner", "{} resources ({:.0f}%)".format(owner_missing, own_pct)),
        ("Pending approvals", "{} items ({:.0f}%)".format(pending, pend_pct)),
        ("Untagged production", "{} resources".format(prod_untagged)),
    ]


def render_dashboard(resources, waste_items, trend_history) -> None:
    """Executive Dashboard view (Req 2.1, 2.6, 3.1, 3.5, 4.1, 4.9, 11.1-11.6)."""
    approval_status = st.session_state["approval_status"]
    render_header(
        "☁️ Smart Cloud Cost Saver",
        "AI-assisted FinOps: find waste, fix tagging gaps, and approve savings faster.",
    )

    kpis = compute_dashboard_kpis(resources, waste_items, approval_status)
    cols = st.columns(5)
    with cols[0]:
        kpi_card("Resources Analyzed", "{:,}".format(kpis["resources_analyzed"]), "AWS resources scanned")
    with cols[1]:
        kpi_card("Potential Monthly Savings", _fmt_money(kpis["potential_monthly_savings"]), "Pending + escalated", COLORS["green"])
    with cols[2]:
        kpi_card("Potential Annual Savings", _fmt_money(kpis["potential_annual_savings"]), "Monthly x 12", COLORS["green"])
    with cols[3]:
        kpi_card("Tag Compliance", "{:.1f}%".format(kpis["tag_compliance_pct"]), "All 3 required tags present", COLORS["blue"])
    with cols[4]:
        kpi_card("Pending Approvals", "{}".format(kpis["pending_approvals"]), "Awaiting decision", COLORS["yellow"])

    left, right = st.columns(2)
    with left:
        section_header("Governance Health Score")
        score = compute_health_score(resources, waste_items, approval_status)
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                number=dict(suffix=" / 100"),
                gauge=dict(
                    axis=dict(range=[0, 100]),
                    bar=dict(color=COLORS["text"]),
                    steps=[
                        dict(range=[0, 50], color="#F4B6B6"),
                        dict(range=[50, 75], color="#F7E3A1"),
                        dict(range=[75, 100], color="#B5E3C6"),
                    ],
                ),
            )
        )
        gauge.update_layout(height=280)
        _style_fig(gauge)
        st.plotly_chart(gauge, use_container_width=True)
        fcols = st.columns(4)
        for col, (label, text) in zip(fcols, _health_factors(resources, approval_status)):
            with col:
                st.caption(label + ": " + text)
    with right:
        section_header("Executive AI Summary")
        summary = generate_ai_summary(resources, waste_items, approval_status)
        st.markdown(
            '<div class="ai-card"><div class="ai-title">🤖 Executive AI Summary</div>'
            '<div class="ai-body">' + _html.escape(summary) + "</div>"
            '<div class="ai-tag">AI-generated (offline, rule-based)</div></div>',
            unsafe_allow_html=True,
        )

    section_header("Business Impact")
    impact = compute_business_impact(resources, waste_items, approval_status)
    icols = st.columns(4)
    with icols[0]:
        kpi_card(
            "Top Cost-Saving Opportunity",
            _fmt_money(impact["top_opportunity_amount"]),
            impact["top_opportunity_category"],
            COLORS["category"].get(impact["top_opportunity_category"], COLORS["accent"]),
        )
    with icols[1]:
        kpi_card(
            "Most Non-Compliant Application",
            impact["most_noncompliant_application"],
            "{:.1f}% tag compliant".format(impact["most_noncompliant_pct"]),
            COLORS["red"],
        )
    with icols[2]:
        kpi_card(
            "Approval Cycle Improvement",
            "{:.0f}% faster".format(impact["cycle_improvement_pct"]),
            "Assumes {} days manual → {} days automated".format(
                CYCLE_TIME_ASSUMPTIONS["manual_baseline_days"],
                CYCLE_TIME_ASSUMPTIONS["automated_days"],
            ),
            COLORS["blue"],
        )
    with icols[3]:
        kpi_card(
            "Estimated Annual Savings",
            _fmt_money(impact["estimated_annual_savings"]),
            "Based on open potential savings",
            COLORS["green"],
        )

    ccols = st.columns(2)
    with ccols[0]:
        by_cat = (
            waste_items.groupby("waste_category")["potential_savings"].sum().reset_index()
        )
        fig = px.bar(
            by_cat,
            x="waste_category",
            y="potential_savings",
            color="waste_category",
            color_discrete_map=COLORS["category"],
            labels={"waste_category": "Category", "potential_savings": "Savings ($/mo)"},
        )
        fig.update_layout(showlegend=False, height=340)
        _style_fig(fig, "Waste Savings by Category")
        st.plotly_chart(fig, use_container_width=True)
    with ccols[1]:
        by_app = resources.groupby("Application")["monthly_cost"].sum().reset_index()
        fig2 = px.pie(by_app, names="Application", values="monthly_cost", hole=0.5)
        fig2.update_layout(height=340)
        _style_fig(fig2, "Monthly Cost by Application")
        st.plotly_chart(fig2, use_container_width=True)


def render_waste_detection(resources, waste_items, trend_history) -> None:
    """Cloud Waste Detection view (Req 5.1-5.4)."""
    render_header(
        "🔍 Cloud Waste Detection",
        "Idle and unused resources that are costing you money every month.",
    )

    selected = st.multiselect(
        "Filter by waste category",
        WASTE_CATEGORIES,
        default=WASTE_CATEGORIES,
        key="waste_category_filter",
    )
    visible = filter_waste_items(waste_items, selected)

    if len(visible) > 0:
        cat_sums = visible.groupby("waste_category")["potential_savings"].sum()
        top_cat = str(cat_sums.idxmax())
        top_cat_amount = float(cat_sums.max())
    else:
        top_cat, top_cat_amount = "N/A", 0.0

    kcols = st.columns(4)
    with kcols[0]:
        kpi_card("Waste Items", "{:,}".format(len(visible)), "Matching the filter", COLORS["blue"])
    with kcols[1]:
        kpi_card("Monthly Cost", _fmt_money(visible["monthly_cost"].sum()), "Spent on wasteful resources", COLORS["red"])
    with kcols[2]:
        kpi_card("Potential Savings", _fmt_money(visible["potential_savings"].sum()), "Per month", COLORS["green"])
    with kcols[3]:
        kpi_card("Top Category", top_cat, _fmt_money(top_cat_amount) + " potential savings", COLORS["category"].get(top_cat, COLORS["accent"]))

    section_header("Waste Items")
    if len(visible) == 0:
        st.info("No waste found for the selected categories.")
        return

    display = visible.rename(
        columns={
            "resource_name": "Resource Name",
            "resource_type": "Resource Type",
            "monthly_cost": "Monthly Cost",
            "waste_category": "Waste Category",
            "potential_savings": "Potential Savings",
        }
    )[
        [
            "Resource Name",
            "Resource Type",
            "Application",
            "Monthly Cost",
            "Waste Category",
            "Potential Savings",
        ]
    ].reset_index(drop=True)
    max_sav = float(display["Potential Savings"].max())
    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Monthly Cost": st.column_config.NumberColumn("Monthly Cost", format="$%.2f"),
            "Potential Savings": st.column_config.ProgressColumn(
                "Potential Savings",
                format="$%.2f",
                min_value=0.0,
                max_value=max_sav if max_sav > 0 else 1.0,
            ),
        },
    )

    ccols = st.columns(2)
    with ccols[0]:
        by_cat = visible.groupby("waste_category")["potential_savings"].sum().reset_index()
        fig = px.bar(
            by_cat,
            x="waste_category",
            y="potential_savings",
            color="waste_category",
            color_discrete_map=COLORS["category"],
            labels={"waste_category": "Category", "potential_savings": "Savings ($/mo)"},
        )
        fig.update_layout(showlegend=False, height=380)
        _style_fig(fig, "Potential Savings by Category")
        st.plotly_chart(fig, use_container_width=True)
    with ccols[1]:
        top10 = (
            visible.sort_values("potential_savings", ascending=False)
            .head(10)
            .sort_values("potential_savings", ascending=True)
        )
        fig2 = px.bar(
            top10,
            x="potential_savings",
            y="resource_name",
            color="waste_category",
            color_discrete_map=COLORS["category"],
            orientation="h",
            labels={
                "potential_savings": "Savings ($/mo)",
                "resource_name": "Resource",
                "waste_category": "Category",
            },
        )
        fig2.update_layout(height=380)
        _style_fig(fig2, "Top 10 Resources by Potential Savings")
        st.plotly_chart(fig2, use_container_width=True)


def render_tag_governance(resources, waste_items, trend_history) -> None:
    """Tag Governance view (Req 6.1-6.5, 7.1-7.4)."""
    render_header(
        "🏷️ Tag Governance",
        "Required-tag compliance: Owner, CostCenter and Environment.",
    )
    gov = compute_tag_governance(resources)

    pct = float(gov["tag_compliance_pct"])
    pct_color = COLORS["green"] if pct > 85 else (COLORS["yellow"] if pct >= 60 else COLORS["red"])
    kcols = st.columns(4)
    with kcols[0]:
        kpi_card("Missing Owner Tags", "{}".format(gov["missing_owner"]), "Blank or 'unknown'", COLORS["red"])
    with kcols[1]:
        kpi_card("Missing Cost Center Tags", "{}".format(gov["missing_cost_center"]), "Cannot allocate cost", COLORS["red"])
    with kcols[2]:
        kpi_card("Missing Environment Tags", "{}".format(gov["missing_environment"]), "Prod/Stg/Dev unknown", COLORS["red"])
    with kcols[3]:
        kpi_card("Tag Compliance", "{:.1f}%".format(pct), "All 3 required tags present", pct_color)

    section_header("Compliance Breakdown")
    tabs = st.tabs(["By Application", "By Environment", "By Cost Center"])
    for tab, group in zip(tabs, ["Application", "Environment", "CostCenter"]):
        with tab:
            breakdown = compute_compliance_breakdown(resources, group)
            if len(breakdown) == 0:
                st.info("No data available.")
                continue
            bar_colors = []
            for v in breakdown["tag_compliance_pct"]:
                if float(v) > 85:
                    bar_colors.append(COLORS["green"])
                elif float(v) >= 60:
                    bar_colors.append(COLORS["yellow"])
                else:
                    bar_colors.append(COLORS["red"])
            fig = go.Figure(
                go.Bar(
                    x=breakdown["group_value"],
                    y=breakdown["tag_compliance_pct"],
                    marker_color=bar_colors,
                    text=["{:.0f}%".format(float(v)) for v in breakdown["tag_compliance_pct"]],
                    textposition="outside",
                    customdata=breakdown["resource_count"],
                    hovertemplate="%{x}<br>%{y:.1f}% compliant<br>%{customdata} resources<extra></extra>",
                )
            )
            fig.update_yaxes(range=[0, 100], title_text="Tag compliance %")
            fig.update_xaxes(title_text=group)
            fig.update_layout(height=360)
            _style_fig(fig, "Tag Compliance by " + group)
            st.plotly_chart(fig, use_container_width=True)

    section_header("Missing Tags by Type")
    missing_df = pd.DataFrame(
        {
            "Tag": ["Owner", "CostCenter", "Environment"],
            "Missing": [
                gov["missing_owner"],
                gov["missing_cost_center"],
                gov["missing_environment"],
            ],
        }
    )
    fig_m = px.bar(
        missing_df,
        x="Tag",
        y="Missing",
        color="Tag",
        color_discrete_sequence=[COLORS["accent"], COLORS["blue"], COLORS["primary"]],
        text="Missing",
    )
    fig_m.update_layout(showlegend=False, height=320)
    _style_fig(fig_m, "Missing Tag Counts")
    st.plotly_chart(fig_m, use_container_width=True)

    section_header("Non-Compliant Resources")
    nc = gov["noncompliant_table"]
    if len(nc) == 0:
        st.success("All resources have the required tags.")
    else:
        nc_display = nc.rename(
            columns={
                "resource_name": "Resource Name",
                "resource_type": "Resource Type",
                "missing_tags": "Missing Tags",
            }
        )
        st.dataframe(nc_display, hide_index=True, use_container_width=True)


def render_ownership_recommendations(resources, waste_items, trend_history) -> None:
    """Ownership Intelligence view (Req 8.2-8.6)."""
    render_header(
        "👤 Ownership Intelligence",
        "Suggested owners for untagged resources. Offline, rule-based simulation of AI recommendations.",
    )
    recs = build_recommendations(resources)
    bands = [confidence_band(c) for c in recs["Confidence %"]]
    n_green = sum(1 for b in bands if b == "Green")
    n_red = sum(1 for b in bands if b == "Red")
    avg_conf = float(recs["Confidence %"].mean()) if len(recs) else 0.0

    kcols = st.columns(4)
    with kcols[0]:
        kpi_card("Untagged Resources", "{}".format(len(recs)), "Missing at least one tag", COLORS["blue"])
    with kcols[1]:
        kpi_card("High Confidence", "{}".format(n_green), "Green: above 90%", COLORS["green"])
    with kcols[2]:
        kpi_card("Needs Review", "{}".format(n_red), "Red: below 70%", COLORS["red"])
    with kcols[3]:
        kpi_card("Average Confidence", "{:.1f}%".format(avg_conf), "Across all suggestions", COLORS["accent"])

    band_colors = {"Green": "#2E9E5B", "Yellow": "#E6B800", "Red": "#D64545"}

    spotlight_name = "ec2-prod-payments-01"
    spot = recs[recs["Resource Name"] == spotlight_name]
    if len(spot) > 0:
        srow = spot.iloc[0]
        sband = confidence_band(srow["Confidence %"])
        section_header("Spotlight")
        st.markdown(
            '<div class="ai-card"><div class="ai-title">🔦 '
            + _html.escape(spotlight_name)
            + '</div><div class="ai-body">Suggested Owner: <b>'
            + _html.escape(str(srow["Suggested Owner"]))
            + "</b> &nbsp; "
            + badge("{}% confidence".format(int(srow["Confidence %"])), band_colors[sband])
            + "<br>Suggested Cost Center: "
            + _html.escape(str(srow["Suggested Cost Center"]))
            + " &nbsp;|&nbsp; Suggested Application: "
            + _html.escape(str(srow["Suggested Application"]))
            + '</div><div class="ai-tag">AI-generated (offline, rule-based)</div></div>',
            unsafe_allow_html=True,
        )

    section_header("Recommendations")
    if len(recs) == 0:
        st.success("No untagged resources. Nothing to recommend.")
        return

    def _band_css(value):
        band = confidence_band(value)
        if band == "Green":
            return "background-color: #2E9E5B; color: #FFFFFF; font-weight: 600"
        if band == "Yellow":
            return "background-color: #E6B800; color: #232F3E; font-weight: 600"
        return "background-color: #D64545; color: #FFFFFF; font-weight: 600"

    styler = recs.style
    if hasattr(styler, "map"):
        styler = styler.map(_band_css, subset=["Confidence %"])
    else:
        styler = styler.applymap(_band_css, subset=["Confidence %"])
    styler = styler.format({"Confidence %": "{}%"})
    st.dataframe(styler, hide_index=True, use_container_width=True)

    st.markdown(
        badge("Green: above 90%", band_colors["Green"])
        + " &nbsp; "
        + badge("Yellow: 70% to 90%", band_colors["Yellow"])
        + " &nbsp; "
        + badge("Red: below 70%", band_colors["Red"]),
        unsafe_allow_html=True,
    )

    section_header("Suggestions Overview")
    ccols = st.columns(2)
    with ccols[0]:
        dist = pd.DataFrame({"Band": bands})
        dist = dist.groupby("Band").size().reset_index(name="Count")
        fig = px.bar(
            dist,
            x="Band",
            y="Count",
            color="Band",
            color_discrete_map=band_colors,
            category_orders={"Band": ["Green", "Yellow", "Red"]},
            text="Count",
        )
        fig.update_layout(showlegend=False, height=340)
        _style_fig(fig, "Confidence Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with ccols[1]:
        by_owner = recs.groupby("Suggested Owner").size().reset_index(name="Suggestions")
        by_owner = by_owner.sort_values("Suggestions", ascending=True)
        fig2 = px.bar(
            by_owner,
            x="Suggestions",
            y="Suggested Owner",
            orientation="h",
            color_discrete_sequence=[COLORS["primary"]],
        )
        fig2.update_layout(height=340)
        _style_fig(fig2, "Suggestions per Owner")
        st.plotly_chart(fig2, use_container_width=True)


def _apply_action(resource_id, new_status, resource_name) -> None:
    """on_click callback: apply one transition and remember a feedback message."""
    if set_status(resource_id, new_status):
        st.session_state["last_action"] = "{} set to {}.".format(resource_name, new_status)
    else:
        st.session_state["last_action"] = None


def _bulk_approve(resource_ids) -> None:
    """on_click callback: approve every given item that is still Pending."""
    applied = 0
    for rid in resource_ids:
        if st.session_state["approval_status"].get(rid) == "Pending":
            if set_status(rid, "Approved"):
                applied += 1
    st.session_state["last_action"] = "Approved {} pending item{}.".format(
        applied, "" if applied == 1 else "s"
    )


def render_approval_tracker(resources, waste_items, trend_history) -> None:
    """Approval Workflow view (Req 9.2-9.7, 2.6, 3.5, 4.9)."""
    render_header(
        "✅ Approval Workflow",
        "Approve, reject or escalate savings. Every decision updates the whole app instantly.",
    )
    approval_status = st.session_state["approval_status"]

    last = st.session_state.get("last_action")
    if last:
        st.success(last)

    # Per-item status and value
    items = waste_items.copy()
    items["status"] = items["resource_id"].map(lambda rid: _status_of(approval_status, rid))

    kcols = st.columns(4)
    for col, status in zip(kcols, APPROVAL_STATUSES):
        subset = items[items["status"] == status]
        with col:
            kpi_card(
                status,
                "{}".format(len(subset)),
                _fmt_money(subset["potential_savings"].sum()) + " per month",
                COLORS["status"][status],
            )

    section_header("Status Overview")
    counts = [int((items["status"] == s).sum()) for s in APPROVAL_STATUSES]
    donut = go.Figure(
        go.Pie(
            labels=APPROVAL_STATUSES,
            values=counts,
            hole=0.55,
            marker=dict(colors=[COLORS["status"][s] for s in APPROVAL_STATUSES]),
            textinfo="label+value",
            sort=False,
        )
    )
    donut.update_layout(height=300)
    _style_fig(donut, "Items by Approval Status")
    st.plotly_chart(donut, use_container_width=True)

    section_header("Review Queue")
    fcols = st.columns(2)
    with fcols[0]:
        status_sel = st.multiselect(
            "Filter by status",
            APPROVAL_STATUSES,
            default=APPROVAL_STATUSES,
            key="approval_status_filter",
        )
    with fcols[1]:
        cat_sel = st.multiselect(
            "Filter by category",
            WASTE_CATEGORIES,
            default=WASTE_CATEGORIES,
            key="approval_category_filter",
        )

    view_df = items[
        items["status"].isin(status_sel) & items["waste_category"].isin(cat_sel)
    ].sort_values("potential_savings", ascending=False, kind="mergesort")

    pending_ids = view_df.loc[view_df["status"] == "Pending", "resource_id"].tolist()
    st.button(
        "Approve all Pending in view ({})".format(len(pending_ids)),
        key="bulk_approve_pending",
        on_click=_bulk_approve,
        args=(pending_ids,),
        disabled=len(pending_ids) == 0,
    )

    if len(view_df) == 0:
        st.info("No items match the selected filters.")
        return

    hcols = st.columns([3, 2, 2, 1.4, 1, 1, 1])
    for col, text in zip(
        hcols, ["Resource", "Category", "Potential Savings", "Status", "", "", ""]
    ):
        with col:
            st.caption(text)

    for _, row in view_df.iterrows():
        rid = row["resource_id"]
        name = row["resource_name"]
        status = row["status"]
        allowed = allowed_actions(status)
        cols = st.columns([3, 2, 2, 1.4, 1, 1, 1])
        with cols[0]:
            st.markdown("**" + str(name) + "**")
            st.caption(str(row["Application"]))
        with cols[1]:
            st.markdown(category_badge(row["waste_category"]), unsafe_allow_html=True)
        with cols[2]:
            st.markdown("**" + _fmt_money(row["potential_savings"]) + "** / mo")
        with cols[3]:
            st.markdown(status_badge(status), unsafe_allow_html=True)
        for col, (label, target) in zip(cols[4:], _ACTION_TARGETS):
            with col:
                st.button(
                    label,
                    key="{}_{}".format(label.lower(), rid),
                    on_click=_apply_action,
                    args=(rid, target, name),
                    disabled=label not in allowed,
                )
        st.markdown(
            '<hr style="margin:4px 0;border:none;border-top:1px solid #E3E8EF;">',
            unsafe_allow_html=True,
        )


def render_savings_realization(resources, waste_items, trend_history) -> None:
    """Savings Realization view (Req 10.1, 10.2, 10.7-10.10)."""
    render_header(
        "💰 Savings Realization",
        "Track savings from identified, to approved, to realized.",
    )
    approval_status = st.session_state["approval_status"]
    savings = compute_savings(waste_items, approval_status)
    approved = savings["approved_savings"]
    realized = savings["realized_savings"]
    rate = (100.0 * realized / approved) if approved > 0 else 0.0

    kcols = st.columns(4)
    with kcols[0]:
        kpi_card("Potential Savings", _fmt_money(savings["potential_savings"]), "Pending + escalated", COLORS["yellow"])
    with kcols[1]:
        kpi_card("Approved Savings", _fmt_money(approved), "Approved items", COLORS["green"])
    with kcols[2]:
        kpi_card("Realized Savings", _fmt_money(realized), "Confirmed on the bill", COLORS["blue"])
    with kcols[3]:
        kpi_card("Realization Rate", "{:.1f}%".format(rate), "Realized / approved", COLORS["accent"])
    st.caption(
        "Annual run-rate of realized savings: {} (realized x 12)".format(_fmt_money(realized * 12))
    )

    ccols = st.columns(2)
    with ccols[0]:
        data = build_comparison_chart_data(waste_items, approval_status)
        labels = list(data.keys())
        values = [float(v) for v in data.values()]
        funnel = go.Figure(
            go.Funnel(
                y=labels,
                x=values,
                text=[_fmt_money(v) for v in values],
                textinfo="text",
                marker=dict(color=[COLORS["yellow"], COLORS["green"], COLORS["blue"]]),
            )
        )
        funnel.update_layout(height=360)
        _style_fig(funnel, "Potential vs Approved vs Realized")
        st.plotly_chart(funnel, use_container_width=True)
    with ccols[1]:
        trend = build_trend_series(trend_history, waste_items, approval_status)
        trend = trend.copy()
        if len(trend) > 0:
            trend["month_label"] = trend["month_label"].astype(str)
            trend.loc[trend.index[-1], "month_label"] = (
                str(trend["month_label"].iloc[-1]) + " (Current)"
            )
        tfig = go.Figure()
        for col_name, label, color in [
            ("potential_savings", "Potential", COLORS["yellow"]),
            ("approved_savings", "Approved", COLORS["green"]),
            ("realized_savings", "Realized", COLORS["blue"]),
        ]:
            tfig.add_trace(
                go.Scatter(
                    x=trend["month_label"],
                    y=trend[col_name],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=3),
                    marker=dict(size=8),
                )
            )
        tfig.update_yaxes(title_text="$ per month")
        tfig.update_layout(height=360, legend=dict(orientation="h", y=-0.15))
        _style_fig(tfig, "Six-Month Savings Trend")
        st.plotly_chart(tfig, use_container_width=True)

    section_header("Approved vs Realized by Category")
    items = waste_items.copy()
    items["status"] = items["resource_id"].map(lambda rid: _status_of(approval_status, rid))
    appr = items[items["status"] == "Approved"]
    if len(appr) == 0:
        st.info("No approved items yet. Approve items in the Approval Workflow to see realized savings.")
        return
    by_cat = (
        appr.groupby("waste_category")[["potential_savings", "realized_savings"]]
        .sum()
        .reset_index()
    )
    bfig = go.Figure()
    bfig.add_trace(
        go.Bar(
            x=by_cat["waste_category"],
            y=by_cat["potential_savings"],
            name="Approved",
            marker_color=COLORS["green"],
            text=[_fmt_money(v) for v in by_cat["potential_savings"]],
            textposition="outside",
        )
    )
    bfig.add_trace(
        go.Bar(
            x=by_cat["waste_category"],
            y=by_cat["realized_savings"],
            name="Realized",
            marker_color=COLORS["blue"],
            text=[_fmt_money(v) for v in by_cat["realized_savings"]],
            textposition="outside",
        )
    )
    bfig.update_layout(barmode="group", height=360)
    bfig.update_yaxes(title_text="$ per month")
    _style_fig(bfig, "Approved vs Realized Savings")
    st.plotly_chart(bfig, use_container_width=True)


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def _reset_demo(waste_items) -> None:
    """on_click callback: reset every approval status to Pending."""
    st.session_state["approval_status"] = {
        rid: "Pending" for rid in waste_items["resource_id"].tolist()
    }


def main() -> None:
    inject_custom_css()
    resources, waste_items, trend_history = load_data()
    init_session_state(waste_items)

    renderers = {
        "Executive Dashboard": render_dashboard,
        "Cloud Waste Detection": render_waste_detection,
        "Tag Governance": render_tag_governance,
        "Ownership Intelligence": render_ownership_recommendations,
        "Approval Workflow": render_approval_tracker,
        "Savings Realization": render_savings_realization,
    }

    with st.sidebar:
        st.markdown('<div class="sidebar-title">☁️ Smart Cloud Cost Saver</div>', unsafe_allow_html=True)
        st.caption("FinOps demo | offline sample data")
        view = st.radio("Navigate", VIEWS, key="nav_view")
        st.divider()
        approval_status = st.session_state["approval_status"]
        pending = _count_status(approval_status, "Pending")
        health = compute_health_score(resources, waste_items, approval_status)
        st.markdown(
            '<div class="sidebar-stat">Pending approvals<br><b>' + str(pending) + "</b></div>"
            '<div class="sidebar-stat">Health score<br><b>' + str(health) + " / 100</b></div>",
            unsafe_allow_html=True,
        )
        st.button("Reset demo", on_click=_reset_demo, args=(waste_items,))

    renderers[view](resources, waste_items, trend_history)


if __name__ == "__main__":
    main()
