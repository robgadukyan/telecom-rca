.PHONY: install data prepare demo eval report reproduce serve test

install:
	python -m pip install -e ".[dev,reports]"

data:
	python -m rca.data.download --workers 3
	python -m rca.data.build_cases

prepare:
	python -m rca.data.build_cases

demo:
	python -m rca.train_demo --fold lozo_A --artifact results/demo_model.pkl

eval:
	@for fold in cv0 cv1 cv2 cv3 cv4 lozo_A lozo_B lozo_C; do \
		python -m rca.eval.run_experiments --fold $$fold --threads 2 --fast || exit $$?; \
	done

report:
	python -m rca.eval.summarize --input results/folds --output results/report

reproduce: data eval report demo

serve:
	python -m uvicorn rca.api:app --host 127.0.0.1 --port 8000

test:
	python -m pytest
