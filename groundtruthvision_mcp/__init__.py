"""GroundTruthVision, powered by retriEVAL: fly a small drone from any MCP client, safely.

Layers, from the bottom up:
  drone      a Drone driver: SimDrone (no hardware) or TelloDrone (Tello EDU)
  safety     SafetyGate: every command is checked here before it reaches a driver
  perception Detector (spot candidates every frame) and Verifier (hover and look
             closer with a vision model before believing a detection)
  mission    Mission: ties them together and keeps the flight log
  server     the MCP tools Claude calls
"""


def use_system_certificates():
    """Trust the certificates the operating system trusts (the macOS keychain),
    as browsers and pip do. Without it, python.org's Python on a Mac, or a VPN
    or security tool that inspects HTTPS, makes downloads (YOLO weights, cloud
    judges) fail with CERTIFICATE_VERIFY_FAILED."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:       # not installed, or an old Python: keep Python's own store
        pass
