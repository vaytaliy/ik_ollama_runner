This script sets up convenient way to run LLMs through Docker pain free
Add gguf files to desired folder and set up yaml config file
UI is available through localhost:9292 


(Example of the config is available)

USAGE (linux):
Use the following command to do full set-up

dist/ik_ollama_runner


BUILD:

pip install -r requirements.txt
pip install pyinstaller
pyinstaller ik_ollama_runner.spec --clean --noconfirm
cp conf.yaml dist/conf.yaml