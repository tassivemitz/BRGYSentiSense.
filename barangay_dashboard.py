"""
BRGYSentiSense - Barangay Dashboard Launcher
Compatible entrypoint for running the unified BRGYSentiSense Decision Support System (Chapter 3 Methodology).
"""
import flet as ft
from thesis import main

if __name__ == "__main__":
    ft.run(main, view=ft.AppView.FLET_APP)
