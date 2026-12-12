"""Open Oversight, the GroundTruthVision camera check: your computer's camera, live checks
on the targets you list, and a choice of evaluator to compare.

    python oversight.py              # http://localhost:8765
    python oversight.py --port 9000

Set the evaluator the same way as for the MCP server, e.g. RETRIEVAL_SERVER and
RETRIEVAL_JUDGE for retriEVAL, OLLAMA_VISION_MODEL for a local Ollama model,
or OPENROUTER_API_KEY for the cloud one. You can switch between them on the page.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from groundtruthvision_mcp import use_system_certificates  # noqa: E402
from groundtruthvision_mcp.oversight import serve  # noqa: E402

use_system_certificates()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Oversight: GroundTruthVision camera check")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps it on this computer")
    a = ap.parse_args()
    serve(a.host, a.port)
