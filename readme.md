This script sets up cpu optimized llama environment through Docker
Tested on consumer grade hardware
Add gguf model files to desired folder ('models' by default) and set up conf.yaml to add/delete and modify model configs
UI is available through localhost:9292, alternatively can open llama ui by clicking on the model button in the models UI menu

USAGE (any system):

python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt 
python main.py

 
BUILD (executable Linux/WSL):

set up venv
pip install -r requirements.txt
pip install pyinstaller
pyinstaller ik_ollama_runner.spec --clean --noconfirm
cp conf.yaml dist/conf.yaml

Use the following command to run:

dist/ik_ollama_runner