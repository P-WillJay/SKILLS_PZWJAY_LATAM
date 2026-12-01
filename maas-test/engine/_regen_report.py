# -*- coding: utf-8 -*-
"""One-off: regenerate report.html for an existing run (verification of the
new renderer + upgrade of legacy reports). Usage:
  python _regen_report.py <run_dir>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report

run_dir = sys.argv[1]
with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
    run = json.load(f)
out = report.generate_report(run, os.path.join(run_dir, "report.html"))
print("regenerated:", out)
print("size: %.1f KB" % (os.path.getsize(out) / 1024))
