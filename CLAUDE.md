# GroundTruthVision MCP: project context for Claude

An MCP server that lets Claude fly a small drone (simulator now, Tello EDU next).
A fast detector finds candidates; **retriEVAL** (separate repo,
`hcarrillo001/retrieval-mcp`) verifies what the camera really shows and checks
the final mission report. The `SafetyGate` always has the last word on movement.

## Purpose (guides every design choice)

Plain detection names things ("backpack"). GroundTruthVision finds **the thing
the user described** and proves it: attributes ("blue", "kid in a grey shirt"),
relationships ("backpack on top of a chair"), things no detector has a class
for ("the toy drone"), each with evidence. Detectors only propose; the
evaluator decides. Prefer changes that make descriptions richer, decisions
better evidenced, or proposals cheaper.

## Layout

- `groundtruthvision_mcp/server.py`: MCP tools; `_build()` picks driver, detector and verifier from env vars
- Decisions are three-way (`mission.decide`): confirmed (yes, at least `confirm_at` sure; default 0.70, `DRONE_CONFIRM_AT` / `set_confirm_threshold`), rejected, or uncertain. `inspect(target)` flies closer and re-judges an uncertain candidate. Oversight has the same threshold as a slider; it is the human's monitor, the agent flies through the MCP tools
- `mission.py`: runs every action through safety gate → detector → verifier, keeps the flight log
- `safety.py`: `SafetyGate` and `FlightBox`; limits from `DRONE_*` env vars. Land and emergency stop are never refused
- `perception.py`: `Detector` / `Verifier` interfaces; `SimDetector`, `SimVerifier`, `OllamaVerifier`, `OpenAIVisionVerifier`
- `retrieval.py`: MCP client to retriEVAL (`RetrievalVerifier`)
- `drone.py`: `Drone` protocol, `SimDrone`, `World` (loaded from `sim/worlds/*.json`)
- `camera.py`: `CameraDrone`, camera mode (`DRONE_DRIVER=camera`): webcam, video file or photo folder, nothing flies. `camera_test.py` runs a whole mission on it from the command line
- `oversight.py` + `groundtruthvision_mcp/oversight.py`/`.html` (Oversight): local web page (stdlib server, port 8765) with the browser's camera; checks listed targets live with a chosen evaluator, logs to `runs/oversight/checks.jsonl`. With YOLO: live boxes over the video (`/api/boxes`), and each box judged on its own crop (`crop()`), green ✓ / red ✗. Live judge (video): YOLO tracks every frame, the judge checks tracked boxes one at a time (`/api/judge`) and re-checks every 10 s. Model races (`gemma3:4b, moondream`) and short answers (`OLLAMA_SHORT=1`). Missions still judge the whole frame per candidate
- `yolo.py`: hybrid detector: standard YOLO (`yolo11s.pt`, COCO classes: people, animals, everyday objects) plus YOLO-World for other words; `target_class()` maps "kid in grey shirt" -> person, "puppy" -> dog. COCO path verified on real photos; YOLO-World path needs CLIP (downloads on first use)
- `evalsearch.py`: recognition by evaluation. `EvalSearchDetector` finds a target with the evaluator alone (zooms into the best of 5 overlapping tiles while the score rises; final box = union of equally good final tiles). `SmartDetector`: YOLO + judge first, eval search when YOLO fails or doesn't know the class. Candidates carry their verdict in `ref` so missions/Oversight don't judge twice. Tested with stand-in judges only so far
- `relations.py`: relationships ("backpack on top of a chair"): `parse_relation()` splits subject / relation / reference; `geometry()` rules out impossible pairs instantly; `RelationDetector` judges a crop holding both boxes (or a wide crop when the reference can't be boxed, e.g. "the floor"). Used first by `SmartDetector` when the target has a relationship
- `tello.py`: real Tello driver. **Untested, no hardware yet**
- `flights.py`: saved missions in `runs/`
- `tests/`: pytest, with `fake_retrieval_server.py` standing in for retriEVAL

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q        # 70 tests, no network or keys needed
python run.py              # MCP over stdio
```

## Key env vars

`DRONE_DRIVER` (sim|camera|tello), `DRONE_CAMERA`, `DRONE_DETECTOR` (yolo|frame), `DRONE_WORLD`, `DRONE_VERIFIER` (retrieval|sim|ollama|openai),
`RETRIEVAL_SERVER`, `RETRIEVAL_PYTHON`, `RETRIEVAL_JUDGE`, `TELLO_HOST`, `DRONE_RUNS_DIR`.
The full list is in the `server.py` docstring and the README.

## Conventions

- Any new driver implements the `Drone` protocol in `drone.py`. Its `capture()` returns a path to a saved image file.
- Any new detector or verifier implements the protocols in `perception.py`.
- Hardware-only deps (djitellopy, opencv, ultralytics) are imported lazily inside the class that needs them, so the sim and tests never need them.
- Refusals are plain sentences Claude can act on, never exceptions.

## Status (as of 2026-12-12)

Done:
- Simulator end to end: scan, verify, approach, report, flight logs.
- Camera mode: webcam / video / photo folder with `WholeFrameDetector` or YOLO. Folder and video are covered by tests (70 pass); the webcam itself and YOLO on real frames still need a run on the laptop.
- retriEVAL integration (candidate checks, `check_claim`, `report_mission`).
- Tello driver and YOLO-World detector written but never run.

Not built yet:
- **Next: run Oversight on the laptop** (`python oversight.py`) and compare
  evaluators on blue vs black backpack: retriEVAL/Nemotron (cloud), Ollama
  small models (`qwen3-vl:4b` default, `qwen3-vl:2b`, `gemma3:4b`, `moondream`). Pick the hover
  evaluator from score separation and seconds. Then `camera_test.py` and `--detector yolo`.
- Railway relay (server on Railway, laptop bridge over a WebSocket).
- Distance sensing on the Tello (`approach` uses a camera estimate).
- Jev for fusing detections.
- Showing frames on retriEVAL's report page.
