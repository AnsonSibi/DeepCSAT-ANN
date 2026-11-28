PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup data notebook train api app test

setup:            ## create venv + install deps
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:             ## download the dataset from Google Drive
	$(PY) -m gdown 14IJWsaVX8OXW97M1fsYb-m9CyjuhchpJ -O data/raw/eCommerce_Customer_support_data.csv

notebook:         ## rebuild + execute the submission notebook
	$(PY) scripts/build_notebook.py
	cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 DeepCSAT_ANN_Submission.ipynb
	$(PY) scripts/fill_notebook_numbers.py

train:            ## retrain final model from the CLI
	cd src && ../$(PY) -m deepcsat.train

api:              ## REST API on http://localhost:8000/docs
	$(PY) -m uvicorn app.api:app --port 8000

app:              ## Streamlit dashboard on http://localhost:8501
	$(PY) -m streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q
