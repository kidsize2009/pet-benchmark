# Re-run the full colour audit on the colourfix1 pack.
$ErrorActionPreference = "Stop"
$env:AUDIT_PACK = "C:\MyProjects\petmotion\tools\pet-benchmark\out\exp\colourfix1\mikki_room_v2"
$env:AUDIT_OUT = "C:\MyProjects\petmotion\tools\pet-benchmark\out\audit\colourfix1"
$env:AUDIT_HONOUR_TAGS = "1"
$env:AUDIT_REPORT = "C:\MyProjects\_reports\pet-benchmark-colourfix1.md"
python scripts\audit\colour_manifest.py
python scripts\audit\colour_audit.py --workers 6 --force
python scripts\audit\colour_endpoints.py
python scripts\audit\colour_build.py
