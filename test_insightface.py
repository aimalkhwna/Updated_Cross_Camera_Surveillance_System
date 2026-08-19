import time
from insightface.app import FaceAnalysis

print("Starting InsightFace...")

start = time.time()

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

print(f"FaceAnalysis created in {time.time() - start:.2f}s")

print("Preparing models...")

start = time.time()

app.prepare(
    ctx_id=-1,
    det_size=(320, 320)
)

print(f"InsightFace prepared in {time.time() - start:.2f}s")
print("SUCCESS")