#!/usr/bin/env bash
set -e
mkdir -p ~/ecsi-hw1/{docs,wheels,fonts} && cd ~/ecsi-hw1
# copy whitley1994.pdf and ECSI-HW1.pdf into ./docs
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
cat > requirements.txt <<'EOF'
numpy
scipy
pandas
pyarrow
matplotlib
joblib
tqdm
jinja2
ipython
ipykernel
jupyter
nbconvert
nbformat
pytest
EOF
pip download -r requirements.txt -d wheels
pip install --no-index --find-links wheels -r requirements.txt
python -m ipykernel install --user --name ecsi-hw1
pip freeze > requirements.lock.txt

# LaTeX (Debian/Ubuntu/WSL). macOS: brew install --cask mactex-no-gui
sudo apt-get update
sudo apt-get install -y latexmk texlive-latex-extra texlive-science \
  texlive-fonts-recommended texlive-xetex texlive-lang-arabic

# Persian report only: download Vazirmatn from github.com/rastikerdar/vazirmatn/releases
# into ./fonts, then:
mkdir -p ~/.fonts && cp fonts/*.ttf ~/.fonts/ 2>/dev/null || true; fc-cache -f

python -c "import numpy,scipy,pandas,pyarrow,matplotlib,joblib,jinja2,IPython;print('python ok')"
latexmk --version | head -1; xelatex --version | head -1
