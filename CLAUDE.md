# GroundTruthVision MCP: project context for Claude

An MCP server that lets Claude fly a small drone (simulator now, Tello EDU next).
A fast detector finds candidates; **retriEVAL** (separate repo,
`hcarrillo001/retrieval-mcp`) verifies what the camera really shows and checks
the final mission report. The `SafetyGate` always has the last word on movement.

## Layout

- `groundtruthvision_mcp/server.py`: MCP tools; `_build()` picks driver, detector and verifier from env vars
- `mission.py`: runs every action through safety gate → detector → verifier, keeps the flight log
- `safety.py`: `SafetyGate` and `FlightBox`; limits from `DRONE_*` env vars. Land and emergency stop are never refused
- `perception.py`: `Detector` / `Verifier` interfaces; `SimDetector`, `SimVerifier`, `OllamaVerifier`, `OpenAIVisionVerifier`
- `retrieval.py`: MCP client to retriEVAL (`RetrievalVerifier`)
- `drone.py`: `Drone` protocol, `SimDrone`, `World` (loaded from `sim/worlds/*.json`)
- `tello.py`, `yolo.py`: real Tello driver and YOLO-World detector. **Untested, no hardware yet**
- `flights.py`: saved missions in `runs/`
- `tests/`: pytest, with `fake_retrieval_server.py` standing in for retriEVAL

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q        # 33 tests, no network or keys needed
python run.py              # MCP over stdio
```

## Key env vars

`DRONE_DRIVER` (sim|tello), `DRONE_WORLD`, `DRONE_VERIFIER` (retrieval|sim|ollama|openai),
`RETRIEVAL_SERVER`, `RETRIEVAL_PYTHON`, `RETRIEVAL_JUDGE`, `TELLO_HOST`, `DRONE_RUNS_DIR`.
The full list is in the `server.py` docstring and the README.

## Conventions

- Any new driver implements the `Drone` protocol in `drone.py`. Its `capture()` returns a path to a saved image file.
- Any new detector or verifier implements the protocols in `perception.py`.
- Hardware-only deps (djitellopy, opencv, ultralytics) are imported lazily inside the class that needs them, so the sim and tests never need them.
- Refusals are plain sentences Claude can act on, never exceptions.

## Status (as of 2026-12-12)

Done:
- Simulator end to end: scan, verify, approach, report, flight logs. All 33 tests pass.
- retriEVAL integration (candidate checks, `check_claim`, `report_mission`).
- Tello driver and YOLO-World detector written but never run.

Not built yet:
- **Testing on this computer with real images or video before flying.** The sim
  camera only returns the fixed PNGs in `sim/photos`, picked by where the
  simulated drone is facing. There is no webcam input, no video-file input and
  no folder-of-photos input. YOLO is only wired up for `DRONE_DRIVER=tello`, so
  the real detector has never run on a real image.
- Railway relay (server on Railway, laptop bridge over a WebSocket).
- Distance sensing on the Tello (`approach` uses a camera estimate).
- Jev for fusing detections.
- Showing frames on retriEVAL's report page.
