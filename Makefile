.PHONY: local local-sana secrets test bundle colab modal modal-check modal-sana-cpu-check modal-sana-cpu modal-sana-t4-check modal-sana-t4 gpu-script kaggle lightning

MODAL_CLI = uv run --locked --no-env-file --group modal python compute/with_modal.py

local:
	uv run --locked python -m eval_lab

local-sana:
	uv run --locked python -m eval_lab.sana --backend "$${EVAL_LAB_BACKEND:-wasm}" --variant "$${EVAL_LAB_VARIANT:-v0-baseline}" --store "$${EVAL_LAB_STORE:-r2://eval-lab}"

secrets:
	uv run --no-env-file --script compute/setup_env.py

test:
	uv run --locked ruff check
	uv run --locked ruff format --check
	uv run --locked pytest -q

bundle:
	git diff --quiet HEAD -- src pyproject.toml uv.lock .python-version || \
		{ echo "Commit changes before packaging the benchmark."; exit 1; }
	mkdir -p dist
	git archive --format=zip -o dist/eval-lab.zip HEAD -- src pyproject.toml uv.lock .python-version

colab: bundle
	@echo "Open compute/colab.ipynb in Colab and upload dist/eval-lab.zip when prompted."

gpu-script: bundle
	uv run --no-project python compute/package_gpu.py

kaggle: bundle
	@test -n "$(KAGGLE_USER)" || { echo "Set KAGGLE_USER to your Kaggle slug."; exit 1; }
	uv run --no-project python compute/package_gpu.py --kaggle-user "$(KAGGLE_USER)"
	@test "$(CREDITS_CONFIRMED)" = yes || \
		{ echo "Check GPU quota before submitting dist/kaggle. See README.md."; exit 1; }
	uvx --python 3.12 --with six kaggle@2.2.5 kernels push -p dist/kaggle --timeout 1200

lightning: gpu-script
	@test -n "$(TEAMSPACE)" && test -n "$(STUDIO)" || \
		{ echo "Set TEAMSPACE=owner/teamspace and STUDIO=studio-name."; exit 1; }
	@test "$(CREDITS_CONFIRMED)" = yes || \
		{ echo "Lightning GPU jobs can incur charges. Check credits first."; exit 1; }
	uv run --script compute/submit_lightning.py "$(TEAMSPACE)" "$(STUDIO)"

modal-check:
	$(MODAL_CLI) check

modal: bundle
	$(MODAL_CLI) launch

modal-sana-cpu-check:
	EVAL_LAB_PROFILE=sana-cpu $(MODAL_CLI) check

modal-sana-cpu: bundle
	EVAL_LAB_PROFILE=sana-cpu $(MODAL_CLI) launch

modal-sana-t4-check:
	EVAL_LAB_PROFILE=sana-t4 $(MODAL_CLI) check

modal-sana-t4: bundle
	EVAL_LAB_PROFILE=sana-t4 $(MODAL_CLI) launch
