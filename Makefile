.PHONY: install test reproduce clean

install:
	pip install --no-cache-dir -e ".[dev]"

test:
	pytest -v tests/

reproduce:
	bash run_all.sh

clean:
	rm -rf results/*.json results/*.csv results/*.dat
