import sys
import traceback

print("Python executable:", sys.executable)
print("Python version:", sys.version)

try:
    import pyspark
    print("PySpark detected version:", pyspark.__version__)
except ImportError:
    print("PySpark not installed")

print("-" * 20)
print("Attempting to import shap...")
try:
    import shap
    print("SHAP imported successfully")
except Exception:
    traceback.print_exc()
