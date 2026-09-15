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

import flet as ft
from prototype_main import main

if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            import streamlit as st
            st.stop()
    except Exception:
        pass
    ft.run(main, view=ft.AppView.FLET_APP)
