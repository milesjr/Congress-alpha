@echo off
REM Congress Alpha Fund — daily paper-trading pass
REM 1. Pull latest STOCK Act disclosures from Capitol Trades
REM 2. Run the fund manager (exits, entries, NAV snapshot, Discord report)
cd /d "C:\Users\Miles\Desktop\Stock Analysis"
.venv\Scripts\python.exe scripts\politicians_full.py fetch --max-pages 1 >> logs\fund_daily.log 2>&1
.venv\Scripts\python.exe scripts\fund_manager.py run >> logs\fund_daily.log 2>&1
