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
