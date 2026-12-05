.PHONY: test demo degraded serve clean

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m ad_feature_bridge.cli demo

degraded:
	PYTHONPATH=$(PYTHONPATH) python3 -m ad_feature_bridge.cli degraded

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m ad_feature_bridge.server --host 0.0.0.0 --port 8000

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} +
	rm -rf data/*.sqlite3*
