PYTHON ?= python3

.PHONY: demo live-seed verify test serve docker-up security

demo:
	$(PYTHON) -X utf8 -m vrule demo

live-seed:
	$(PYTHON) -X utf8 run_live_demo.py --seed 999

verify:
	$(PYTHON) -X utf8 verify_all.py

test:
	$(PYTHON) -X utf8 -m pytest -v phase5_clean/tests/test_dsl_and_leakage.py tests/test_vrule_security_and_api.py

serve:
	$(PYTHON) -X utf8 -m vrule serve --dev-sandbox --state-db ./data/vrule_dev.db

docker-up:
	docker compose up --build -d

security:
	$(PYTHON) -X utf8 -m bandit -r vrule phase5_clean/src/dsl_engine.py -ll
	$(PYTHON) -X utf8 -m pip_audit -r requirements-lock.txt
