# scripts/hardware_report.py
import platform, os, json
import tensorflow as tf
import psutil

info = {
    "python_version": platform.python_version(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    "tensorflow_version": tf.__version__,
    "tf_devices": [d.name for d in tf.config.list_physical_devices()],
    "env": {k:v for k,v in os.environ.items() if k in ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"]}
}

os.makedirs("results", exist_ok=True)
with open("results/hardware.txt", "w") as f:
    f.write(json.dumps(info, indent=2))

print("Wrote results/hardware.txt")
print(json.dumps(info, indent=2))
