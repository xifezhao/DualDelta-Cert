.PHONY: install test lint reproduce clean

install:
	pip install --no-cache-dir -e ".[dev]"

test:
	pytest -v tests/

lint:
	python3 -m compileall -q src experiments tests

reproduce:
	bash run_all.sh

clean:
	rm -rf results/*.json results/*.csv results/*.dat
