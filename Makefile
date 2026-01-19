ENV_NAME := pyg38
ENV_FILE := environment.yml

.PHONY: setup env kernel download clean-data

setup: env kernel download

env:
	conda env create -f $(ENV_FILE) -n $(ENV_NAME) || conda env update -f $(ENV_FILE) -n $(ENV_NAME)

kernel:
	conda run -n $(ENV_NAME) python -m ipykernel install --user --name $(ENV_NAME) --display-name "$(ENV_NAME)"

download:
	conda run -n $(ENV_NAME) python -m dataloaders.download_data

clean-data:
	rm -rf data/CIDDS-001 data/.download_complete
