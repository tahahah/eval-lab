.PHONY: local test bundle colab modal

local:
	uv run --locked python -m eval_lab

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

modal: bundle
	@test "$(CREDITS_CONFIRMED)" = yes || \
		{ echo "Check Modal credit balance and spend limit first. See README.md."; exit 1; }
	uv run --locked --group sky sky launch --down -c eval-lab-modal compute/modal.yaml
