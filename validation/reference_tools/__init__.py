"""Reference-only harness. Configure paths with environment variables."""
import os
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
UPSTREAM = os.path.abspath(os.environ["NGSPICE_SOURCE"])
NGSPICE = os.path.abspath(os.environ.get("NGSPICE", "/usr/bin/ngspice"))
PROBE = os.path.abspath(os.environ.get("PROBE",os.path.join(ROOT,"probe")))
