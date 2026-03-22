# myapp.spec
from PyInstaller.utils.hooks import collect_all
from PyInstaller.building.build_main import Analysis, PYZ, EXE

all_datas       = []
all_binaries    = []
all_hiddenimports = []

with open('requirements.txt') as f:
    packages = [
        line.split('==')[0].strip()
        for line in f
        if line.strip() and not line.startswith('#')
    ]

for package in packages:
    try:
        datas, binaries, hiddenimports = collect_all(package)
        all_datas          += datas
        all_binaries       += binaries
        all_hiddenimports  += hiddenimports
        print(f"Collected: {package}")
    except Exception as e:
        print(f"Skipped: {package} ({e})")

# ── Build ──────────────────────────────────────────────────────
a = Analysis(
    ['main.py'],
    pathex=['.'],
    binaries=all_binaries,
    datas=all_datas,
    hiddenimports=all_hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name='ik_ollama_runner',
    debug=False,
    strip=False,
    upx=True,
    console=True,
    onefile=True,
)