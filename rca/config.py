"""Shared constants: KPI channels, root-cause taxonomy, project paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

WINDOW = 128
SAMPLING_HZ = 10

NUMERIC_CHANNELS = [
    "RSRP", "DL_BLER", "DL_MCS", "UL_BLER", "UL_MCS", "UL_NPRB", "UL_SNR",
    "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "PRBs_DL_Current", "PRBs_UL_Current",
    "PRB_Utilization_DL", "PRB_Utilization_UL", "UL_NumberOfPackets", "DL_NumberOfPackets",
]
CATEGORICAL_CHANNELS = ["UL_Protocol", "DL_Protocol"]
CHANNELS = NUMERIC_CHANNELS + CATEGORICAL_CHANNELS
N_CH = len(CHANNELS)
CH_INDEX = {c: i for i, c in enumerate(CHANNELS)}

# Heavy-tailed, zero-inflated count/volume channels get a signed-log transform.
LOG_CHANNELS = {
    "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "UL_NumberOfPackets", "DL_NumberOfPackets",
    "UL_NPRB", "PRBs_DL_Current", "PRBs_UL_Current",
}
PROTOCOL_CODE = {"": 0, "None": 0, "TCP": 1, "UDP": 2}

# Root-cause taxonomy. `family` groups the 11 fine-grained TelecomTS anomaly types into the
# five operational categories named in the project proposal (our own grouping, documented in README).
ROOT_CAUSES = [
    "High Network Congestion (Gradual Buildup)",
    "High Network Congestion (Sudden Spike)",
    "Buffer Overflow (Gradual Buildup)",
    "Co-Channel Interference (Mild)",
    "Co-Channel Interference (Severe)",
    "Jamming",
    "Doppler Shift (Severe)",
    "Faulty Handover Algorithm (Too Frequent)",
    "Antenna Failure",
    "Faulty RF Filters (Temporal)",
    "Resource Allocation Bugs",
]
CAUSE_INDEX = {c: i for i, c in enumerate(ROOT_CAUSES)}
N_CAUSES = len(ROOT_CAUSES)

FAMILY_OF = {
    "High Network Congestion (Gradual Buildup)": "Congestion / capacity",
    "High Network Congestion (Sudden Spike)": "Congestion / capacity",
    "Buffer Overflow (Gradual Buildup)": "Congestion / capacity",
    "Co-Channel Interference (Mild)": "Interference",
    "Co-Channel Interference (Severe)": "Interference",
    "Jamming": "Interference",
    "Doppler Shift (Severe)": "Mobility degradation",
    "Faulty Handover Algorithm (Too Frequent)": "Mobility degradation",
    "Antenna Failure": "Hardware / RF fault",
    "Faulty RF Filters (Temporal)": "Hardware / RF fault",
    "Resource Allocation Bugs": "Scheduler / software",
}
FAMILIES = sorted(set(FAMILY_OF.values()))
FAMILY_INDEX = {f: i for i, f in enumerate(FAMILIES)}
CAUSE_TO_FAMILY_IDX = [FAMILY_INDEX[FAMILY_OF[c]] for c in ROOT_CAUSES]

SHORT = {
    "High Network Congestion (Gradual Buildup)": "Congestion (gradual)",
    "High Network Congestion (Sudden Spike)": "Congestion (spike)",
    "Buffer Overflow (Gradual Buildup)": "Buffer overflow",
    "Co-Channel Interference (Mild)": "CCI (mild)",
    "Co-Channel Interference (Severe)": "CCI (severe)",
    "Jamming": "Jamming",
    "Doppler Shift (Severe)": "Doppler shift",
    "Faulty Handover Algorithm (Too Frequent)": "Faulty handover",
    "Antenna Failure": "Antenna failure",
    "Faulty RF Filters (Temporal)": "Faulty RF filters",
    "Resource Allocation Bugs": "Resource-alloc. bug",
}
