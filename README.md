# GroundTruthVision

*Powered by [retriEVAL](https://github.com/hcarrillo001/retrieval-mcp).*

Fly a small drone from Claude, Cursor or any MCP client, and never take its word
for what it saw. **The drone flies; retriEVAL evaluates, live.** A safety gate
the AI can't talk its way past keeps the flight safe; retriEVAL decides what the
camera really shows before the drone acts on it or reports it.

It runs in a **simulator today** and is built to swap in a **Tello EDU**.

## What it's for

**Plain detection names things. GroundTruthVision finds the thing you
described, and proves it.**

A detector says "backpack at (x, y)". It can't tell which backpack, what it's
on, or whether it's the one you meant. GroundTruthVision takes the whole
description and checks every part of it:

| You ask for | Plain detection | GroundTruthVision |
|---|---|---|
| "blue backpack" | any backpack | each backpack judged; the black one rejected |
| "kid in a grey shirt" | any person | the person boxed, then age and shirt colour checked |
| "backpack on top of a chair" | backpacks and chairs, unrelated | both found, the pair checked for position, the judge shown both |
| "the toy drone" | nothing (not one of its classes) | the evaluator searches for it itself, zooming in |
| "found it" in a report | no way to check | every claim checked against the frames and flight log |

Every find comes with its evidence: the frame, the score, and the judge's
reason. A detector is fast and fooled easily; the evaluator decides.

## The idea

> "Find the blue backpack."

1. The drone takes off and turns on the spot, looking.
2. A fast detector spots candidates on every frame. It knows *backpack*, not
   *blue*, so a black backpack fools it.
3. For each candidate the drone **hovers** while **retriEVAL** scores the claim
   "There is a blue backpack in view" against the frame with its
   `visual_faithfulness` metric. It splits the claim into parts ("a backpack",
   "it is blue") and checks each: the black backpack scores 0.5 and is
   rejected, the blue one scores 1.0 and is confirmed.
4. It turns to face the target and flies to about a metre away. Mid-flight,
   `check_claim` lets Claude have retriEVAL check anything it is about to say
   ("the backpack is on the couch") against what the camera sees now.
5. After landing, `report_mission` sends Claude's report to retriEVAL with two
   kinds of evidence: the frames the camera captured, and the flight log as
   plain sentences. "Found the blue backpack" passes because a frame shows it;
   "flew 262 cm" passes because the log records it. Each claim says which backed
   it. Anything neither supports comes back `accepted: false` with the claims to fix.

## Layers

```
Claude ──MCP──> server.py     the tools Claude calls
                mission.py    runs every action through the steps below, keeps the log
                safety.py     SafetyGate: refuses unsafe commands before they fly
                perception.py Detector: fast candidates on every frame
                retrieval.py  ──MCP──> retriEVAL: scores candidates, claims, the report
                drone.py      SimDrone, or tello.py for the real Tello EDU
```

GroundTruthVision talks to retriEVAL MCP to MCP: it starts retriEVAL as a local server
and keeps one session open for the flight. Local, because the frames are files
on this computer.

The rule: **Claude decides where to go, the safety gate decides whether it's
allowed, and the gate always wins.** Refusals come back as plain sentences
Claude can act on ("that move would leave the flight box"), and nothing is flown.

## Tools

| Tool | What it does |
|---|---|
| `start_mission(goal)` | New mission and a fresh flight log; says which evaluator is in use |
| `takeoff` / `land` | Take off to ~80 cm; land |
| `move(direction, cm)` | forward, back, left, right, up, down; 20-200 cm |
| `rotate(degrees)` | Positive turns right, negative left |
| `look(target)` | What the detector sees right now (candidates only) |
| `scan_for(target)` | Turn and look; hover while retriEVAL checks each candidate; stop on a confirmed match |
| `approach(target)` | Fly toward a confirmed target, stop ~1 m away |
| `check_claim(claim)` | retriEVAL checks a claim against what the camera sees now |
| `status` | Position, height, heading, battery, clock |
| `emergency_stop` | Cut the motors. On a real drone it drops |
| `report_mission(summary)` | retriEVAL checks the report against the mission's frames; save the log |
| `list_flights()` | Saved missions, newest first: goal, what was confirmed, look-alikes rejected, report verdict |
| `get_flight_log(mission_id, show_frames)` | Open a saved flight: every retriEVAL check with its score and reason; `show_frames` returns the camera frames as images |

## Safety limits

Set by environment variables; defaults suit a small drone indoors.

| Variable | Default | Meaning |
|---|---|---|
| `DRONE_MAX_HEIGHT_CM` | 200 | Ceiling |
| `DRONE_MIN_HEIGHT_CM` | 30 | Lowest it may fly; below that, land |
| `DRONE_MAX_MOVE_CM` | 200 | Longest single move |
| `DRONE_WALL_MARGIN_CM` | 40 | Keep-out distance from the flight box edge |
| `DRONE_BATTERY_FLOOR` | 20 | Below this it refuses moves and lands itself |
| `DRONE_TAKEOFF_BATTERY` | 30 | Minimum battery to take off |
| `DRONE_BOX_CM` | 400 | Real drone: size of the flight box around take-off |

Landing and emergency stop are never refused.

## Run it in the simulator

```bash
pip install -r requirements.txt
python -m pytest -q                 # 70 tests, no drone, network or API key needed
python run.py                       # MCP over stdio
```

Cursor (`~/.cursor/mcp.json`) or Claude Desktop:

```json
{
  "mcpServers": {
    "groundtruthvision": {
      "command": "/Users/hcarrillo/Workspace/groundtruthvision-mcp/.venv/bin/python",
      "args": ["/Users/hcarrillo/Workspace/groundtruthvision-mcp/run.py"],
      "env": {
        "RETRIEVAL_SERVER": "/Users/hcarrillo/Workspace/retrieval-mcp/retrieval-mcp/server.py",
        "RETRIEVAL_PYTHON": "/Users/hcarrillo/Workspace/retrieval-mcp/.venv/bin/python",
        "RETRIEVAL_JUDGE": "nemotron",
        "OPENROUTER_API_KEY": "sk-or-..."
      }
    }
  }
}
```

Then ask: *"Start a mission to find the blue backpack, take off, scan for it,
approach it, land, and report what you found."*

The simulated room is `sim/worlds/living_room.json`. Its camera shows the
pictures in `sim/photos`; replace them with photos of your own room and
retriEVAL judges real images.

## Test on your computer's camera first

### Oversight (live page)

```bash
python oversight.py            # open http://localhost:8765
```

A page with your camera, a list of targets (put the look-alike next to the
real one: "blue backpack", "black backpack"), and a choice of evaluator:
retriEVAL, a local Ollama model, or a cloud model. Click **Check this frame**
or turn on **Auto**; each target gets confirmed or rejected with its score,
the reason and how long the check took (that is how long the drone would have
to hover). You can also check a photo file. Every check is appended to
`runs/oversight/checks.jsonl`, so you can compare evaluators afterwards.

**Racing models.** Type several Ollama models in the Model box, comma between
(`gemma3:4b, moondream`): each one judges every target on the same frame, with
its own chip and scoreboard row, so you see which is right and how fast.
**Short answers** asks the judge only for yes/no and a score (no description or
reason), which is much faster; `OLLAMA_SHORT=1` does the same for missions.
Changing the targets stops a check that is still running.

**Threshold and "get closer".** *Confirm at* sets how sure the judge must be
(70% by default; try 90 or 95). A yes below the bar is not a find: it is shown
in amber as "maybe · get closer". For missions the agent has the same bar
(`DRONE_CONFIRM_AT`, or the `set_confirm_threshold` tool) and an `inspect`
tool: the drone flies toward an uncertain candidate in steps and the judge
looks again after each, until it is confirmed, rejected, or as close as the
safety gate allows. Oversight is the monitor; the agent does the flying.

**Live judge (video).** Tick it (needs YOLO): YOLO follows every box on every
frame, and the judge works through the boxes one at a time in the background,
never-judged boxes first, then re-checks each about every 10 s. Each ✓/✗ stays
on its box as it moves. Relationships get the box's surroundings. Best with
Short answers and a small model (moondream). If no model is named, Oversight
uses the best vision model you have installed in Ollama.

**Detector.** Two YOLO models, each where it is strongest: a standard YOLO
(`yolo11s.pt`) for people, animals and the other everyday things it was trained
on (dog, cat, bird, horse, cup, chair, ...), and YOLO-World for anything else.
Words are mapped to what to box: *kid, man, toddler* are boxed as a person;
*puppy, labrador* as a dog; *kitten* as a cat. The evaluator then judges the
details ("kid in a grey shirt", "golden puppy") on each box, enlarged if small,
and says what it saw.

**Detector choices** (the Detector box on the page, or `DRONE_DETECTOR` for missions):

| Choice | How it finds the target | Speed |
|---|---|---|
| **Smart** (default) | YOLO boxes, each judged; if none passes, or YOLO doesn't know the thing ("toy drone", "red ball"), the evals search for it themselves | YOLO-fast when it works |
| **YOLO only** | YOLO boxes, each judged | ~0.3 s + one judge call per box |
| **Evals only** | No YOLO: the evaluator looks at the whole frame, then zooms into the best of five overlapping tiles while the score rises; the last tiles that still pass are the box. Finds anything you can describe | 6 looks if absent, up to ~16 if found |
| **Whole frame** | The whole picture to the judge, no box | one judge call |

The page draws the evals' search as it happens: every tile it looked at, with
its score, zooming in on the target.

**Live boxes.** With `pip install ultralytics` (weights download on first use),
tick *Live boxes*: the detector draws a
box around every candidate on the video, as fast as it runs. When a check
runs, each box is judged on its own crop, so with two backpacks in view the
blue one turns green (✓ blue backpack) and the black one red (✗ not blue
backpack). Boxes keep their verdict as they move, for about 20 seconds.

### Whole mission on the camera

Camera mode runs the real mission (scan, hover-and-verify, approach, report)
with nothing flying: the safety gate and flight log work as on the Tello, but
every picture comes from your computer.

```bash
pip install opencv-python                              # webcam or video
python camera_test.py "blue backpack"                  # built-in webcam (index 0)
python camera_test.py "blue backpack" --source clip.mp4
python camera_test.py "blue backpack" --source my_photos/
```

| Source | How it behaves |
|---|---|
| Webcam (`0`, `1`, ...) | Each look grabs a live frame. Hold the target and a look-alike in view while it scans |
| Video file | Plays along the mission clock: each turn or move skips ahead by the time it would take |
| Folder of photos | Name order; each turn or move goes to the next photo |

The detector is YOLO-World if `ultralytics` is installed, otherwise
`--detector frame`, which sends each whole frame to retriEVAL (slower, but no
YOLO needed). Set the evaluator as below; the simulator's stand-in can't judge
real pictures and says so.

From Claude Desktop or Cursor, set `DRONE_DRIVER=camera` and `DRONE_CAMERA`
(webcam index, video file or folder) in the server's `env`, plus
`DRONE_DETECTOR=yolo` or `frame` if you want to choose. On a Mac, allow camera
access for the app that runs the server (System Settings > Privacy & Security >
Camera).

### Small local models for testing

For trying things out, a small vision model in [Ollama](https://ollama.com) is
enough. It runs on the laptop: free, private, no rate limit.

```bash
ollama pull qwen3-vl:4b            # the default, ~3.3 GB
DRONE_VERIFIER=ollama python oversight.py
```

| Model | Size | Notes |
|---|---|---|
| `qwen3-vl:2b` | ~1.9 GB | Smallest Qwen; fast, can be less consistent |
| `qwen3-vl:4b` | ~3.3 GB | Default: best small all-rounder |
| `gemma3:4b` | ~3 GB | Runs well on small GPUs |
| `moondream` | ~1.7 GB | Tiny and fast; weakest at following the JSON reply format |
| `qwen3-vl:8b` | larger | When the small ones miss colours or details |

Pick one in the page's Model box (it suggests these) or set `OLLAMA_VISION_MODEL`.
Pull the ones you want to compare and run the same scene through each.

## The evaluator: retriEVAL

retriEVAL is the evaluator whenever GroundTruthVision can find it. Point GroundTruthVision at
your retriEVAL checkout and give retriEVAL a judge that can see images:

| Variable | Meaning |
|---|---|
| `RETRIEVAL_SERVER` | Path to retriEVAL's `server.py` (default `~/Workspace/retrieval-mcp/retrieval-mcp/server.py`) |
| `RETRIEVAL_PYTHON` | A Python with retriEVAL's requirements installed (default: GroundTruthVision's own) |
| `RETRIEVAL_JUDGE` | `nemotron` for NVIDIA via OpenRouter; empty for retriEVAL's default judge |

Judges for these checks:

| Judge | Setup | When |
|---|---|---|
| NVIDIA Nemotron | `RETRIEVAL_JUDGE=nemotron` + `OPENROUTER_API_KEY` | Developing: free, rate limited (~20/min), may log images |
| Claude | `ANTHROPIC_API_KEY`, leave `RETRIEVAL_JUDGE` empty | Accurate; paid |
| Local vision model | `RETRIEVAL_JUDGE_BACKEND=ollama`, `RETRIEVAL_JUDGE_MODEL=qwen3-vl:4b` | Real flights over your home: free, private, no rate limits |

Each check's time is recorded as `hover_s` in the flight log, so you can
measure your setup before flying.

`DRONE_VERIFIER` overrides the choice: `retrieval` (the default when retriEVAL
is found), `sim` (the simulator's stand-in, no keys needed), or `ollama` /
`openai` to call a vision model directly without retriEVAL.

## Real Tello EDU (next)

```bash
pip install djitellopy opencv-python ultralytics
python tello_join_wifi.py "Home WiFi" "password"   # once, while joined to the Tello's own Wi-Fi
DRONE_DRIVER=tello TELLO_HOST=192.168.1.57 python run.py   # the address your router gave the Tello
```

The Tello and this computer must be on the same 2.4 GHz network, not a guest
network (guest networks usually stop devices seeing each other). Reserve the
Tello's address in your router so `TELLO_HOST` stays right. The computer's
firewall must let UDP ports 8889, 8890 and 11111 in (commands, state, video).

`tello.py` and `yolo.py` (YOLO-World, an open-vocabulary detector) implement the
same interfaces as the simulator but are **untested until they meet real
hardware**. The Tello has no GPS: position is dead reckoning from the commanded
moves, so keep the wall margin generous. Put the Tello EDU on your home Wi-Fi
(station mode) so this computer keeps its internet connection.

## Not built yet

- Railway relay: the server running on Railway with the laptop bridge dialling
  out to it over a WebSocket with signed commands.
- Distance sensing on the Tello: it has no rangefinder, so `approach` relies on
  an estimate from the camera and the wall margin.
- Jev for fusing detections into decisions, to be compared against plain rules
  on recorded flights.
- Showing the report's frames on retriEVAL's report page (it lists the claims
  and verdicts today, not the images).
