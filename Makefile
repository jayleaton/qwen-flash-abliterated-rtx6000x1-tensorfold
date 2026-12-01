# make check: the fast checks every commit passes (the pre-commit hook). make check-full: those and the slow
# tests (every selftest, the mock bench, bundle and soak), before a pull request.
RUFF ?= uvx ruff@0.17.6
# The branch the whitespace check diffs against; a checkout with no origin/main diffs against HEAD.
BASE ?= $(if $(shell git rev-parse --verify -q origin/main),origin/main,HEAD)
MAX_LINES := 600
SHELL_SCRIPTS := bin/recipe $(wildcard scripts/*.sh)
# The template parts a hosted recipe does not own: the real-names scan covers these and passes the rest; the credits
# name the real model and its authors.
TEMPLATE_PARTS := kit testkit templates hardware docs tests scripts bin pyproject.toml ':(exclude)docs/CREDITS.md'

# Every recipe this repository hosts beside the kit: its tests run with the kit's own. The kit's test
# fixtures are not recipes.
HOSTED_RECIPES := $(patsubst %/recipe.toml,%,$(shell git ls-files -co --exclude-standard -- '*/recipe.toml' ':(exclude)tests'))

.PHONY: check check-full lint shell test test-full imports scrub names lines whitespace

# The fast checks run side by side; the slow tests after them, one at a time (a busy CPU moves bench verdicts).
check:
	@$(MAKE) --no-print-directory -j4 lint shell test imports scrub names lines whitespace

check-full: check
	@$(MAKE) --no-print-directory test-full

lint:
	$(RUFF) check .
	$(RUFF) format --check .

shell:
	shellcheck $(SHELL_SCRIPTS)

test:
	PYTHONPATH=kit:testkit/src python3 -m unittest discover -s tests
	PYTHONPATH=testkit/src python3 -m unittest discover -s testkit/tests
	@for recipe in $(HOSTED_RECIPES); do \
		PYTHONPATH=kit:testkit/src python3 -m unittest discover -s "$$recipe/tests" || exit 1; \
	done

test-full:
	PYTHONPATH=kit:testkit/src python3 -m unittest discover -s tests -p 'full_*.py'

imports:
	! grep -rnE '^\s*(from|import)\s+recipe_kit' testkit

scrub:
	bin/recipe publish-check .

names:
	python3 scripts/real_names.py $(TEMPLATE_PARTS)

lines:
	python3 scripts/max_lines.py $(MAX_LINES) ':(exclude)*.patch'

whitespace:
	# A recipe's *.patch files are format-patch bytes the engine tree check pins: never edited, so never checked.
	git diff --check $$(git merge-base $(BASE) HEAD) -- . ':(exclude)*.patch'
	git diff --check --cached -- . ':(exclude)*.patch'
