"""
================================================================================
BRGYSentiSense - Admin Dashboard (BaranGAI Decision Support System Launcher)
================================================================================
Description: Launches the executive triage monitor and case queue directly.
             Features 7-day sentiment trend, 5-sector breakdown, active queue,
             HITL approval/override, and Community Intervenor Rubric audit.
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

# Pre-set environment to launch directly into the Admin Dashboard view
os.environ["BRGY_INITIAL_VIEW"] = "admin"
if any("streamlit" in arg for arg in sys.argv) or "STREAMLIT_SERVER_PORT" in os.environ:
    print("[INFO] admin_dashboard.py is a Flet application. For Streamlit web view, please run: streamlit run web_dashboard.py", file=sys.stderr)
    sys.exit(0)

from prototype_main import main, launch_flet_dashboard

if __name__ == "__main__":
    launch_flet_dashboard(main, app_title="Barangay SentiSense - Admin Decision Support", preferred_port=8552)

