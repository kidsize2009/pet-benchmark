# Re-run the full colour audit on the colourfix2 pack.
$ErrorActionPreference = "Stop"
$env:AUDIT_PACK = "C:\MyProjects\petmotion\tools\pet-benchmark\out\exp\colourfix2\mikki_room_v2"
$env:AUDIT_OUT = "C:\MyProjects\petmotion\tools\pet-benchmark\out\audit\colourfix2"
$env:AUDIT_HONOUR_TAGS = "1"
python scripts\audit\colour_manifest.py
python scripts\audit\colour_audit.py --workers 4
python scripts\audit\colour_endpoints.py
python scripts\audit\colour_build.py
