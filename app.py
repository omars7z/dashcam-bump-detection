"""
Legacy entry point — use the web dashboard instead:

    streamlit run dashcam_webapp/app.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
webapp = ROOT / "dashcam_webapp" / "app.py"

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(webapp)], cwd=str(ROOT))
