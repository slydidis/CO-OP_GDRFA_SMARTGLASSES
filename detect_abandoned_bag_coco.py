"""
Launcher: run the real script inside Fraud-Detection-Smart-Glasses so this works:

  cd W:\\CO-OP_GDRFA_SMARTGLASSES
  python detect_abandoned_bag_coco.py "path\\to\\image.jpg"
"""

import os
import runpy
import sys

_APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Fraud-Detection-Smart-Glasses")
_script = os.path.join(_APP, "detect_abandoned_bag_coco.py")

if not os.path.isfile(_script):
    raise FileNotFoundError(f"Expected script at: {_script}")

os.chdir(_APP)
sys.path.insert(0, _APP)
runpy.run_path(_script, run_name="__main__")
