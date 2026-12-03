"""
================================================================================
BRGYSentiSense - Resident Dashboard (Citizen Portal Launcher)
================================================================================
Description: Launches the citizen feedback & grievance chatbot directly.
             Accepts inputs in Bikol-Naga, Filipino/Tagalog, English, & Taglish.
Manuscript:  MULTILINGUAL SENTIMENT ANALYSIS AND ISSUE CLASSIFICATION OF 
             RESIDENT FEEDBACK USING MBERT AND XLM-ROBERTA FOR LOCAL GOVERNANCE 
             DECISION SUPPORT
Authors:     Team ALFONSO (CSPC CCS) · Validated by Partner BLGU Naga
================================================================================
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def main() -> None:
    os.environ["BRGY_INITIAL_VIEW"] = "resident"
    from prototype_main import launch_flet_dashboard
    from prototype_main import main as app_main

    launch_flet_dashboard(
        app_main,
        app_title="Barangay SentiSense - Resident Portal",
        preferred_port=8551,
    )


if __name__ == "__main__":
    main()
