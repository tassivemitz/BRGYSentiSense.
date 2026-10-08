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

# Pre-set environment to launch directly into the Resident Portal view
os.environ["BRGY_INITIAL_VIEW"] = "resident"
if any("streamlit" in arg for arg in sys.argv) or "STREAMLIT_SERVER_PORT" in os.environ:
    print("[INFO] resident_dashboard.py is a Flet application. For Streamlit web view, please run: streamlit run web_dashboard.py", file=sys.stderr)
    sys.exit(0)

from prototype_main import main, launch_flet_dashboard

if __name__ == "__main__":
    launch_flet_dashboard(main, app_title="Barangay SentiSense - Resident Portal", preferred_port=8551)

