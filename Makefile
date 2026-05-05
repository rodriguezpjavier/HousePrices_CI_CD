# Makefile[cite: 1]
install:
# 	pip install -r requirements.txt
	python -m pip install --upgrade pip && python -m pip install -r requirements.txt
train:
	python src/train.py
validate:
	python src/validate.py
all: install train validate