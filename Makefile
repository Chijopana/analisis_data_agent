.PHONY: help install dev run test cov lint fmt typecheck security docker clean

help:
	@echo "install    Instala dependencias de ejecucion"
	@echo "dev        Instala dependencias de desarrollo"
	@echo "run        Arranca la aplicacion"
	@echo "test       Ejecuta los tests"
	@echo "cov        Tests con informe de cobertura"
	@echo "lint       Ruff (lint + formato)"
	@echo "fmt        Aplica formato"
	@echo "typecheck  Mypy sobre src/agent"
	@echo "security   Solo las pruebas de seguridad"
	@echo "docker     Construye la imagen endurecida"
	@echo "clean      Borra cachés"

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

run:
	streamlit run app.py

test:
	pytest -q

cov:
	pytest -q --cov=agent --cov-report=term-missing --cov-report=html

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff check . --fix
	ruff format .

typecheck:
	mypy src/agent

security:
	pytest tests/test_code_policy.py tests/test_sandbox.py -q

docker:
	docker build -t analisis-data-agent .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -not -path "./.venv*/*" -exec rm -rf {} + 2>/dev/null || true
