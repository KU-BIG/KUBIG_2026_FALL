"""Finish this acquisition attempt with validation; never start generation."""
import json,time,subprocess,sys
from pathlib import Path
P=Path("cellflux_jump/evaluation_design/expanded_manifest")
report=P/"download_report.json"
started=time.monotonic()
while True:
 d=json.loads(report.read_text())
 if d["status"]=="complete":
  result=subprocess.run([sys.executable,"cellflux_jump/scripts/validate_expanded_acquisition.py"])
  print("VALIDATION_EXIT",result.returncode,flush=True)
  sys.exit(result.returncode)
 if d["status"]=="failed":
  print("ACQUISITION_FAILED",d.get("error"),flush=True);sys.exit(1)
 if time.monotonic()-started>6*3600:
  print("WAIT_TIMEOUT_NO_VALIDATION_RUN",flush=True);sys.exit(2)
 time.sleep(20)
