VOICE := en_US-lessac-medium
VOICE_URL := https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium

.PHONY: dev check lint typecheck test integration voice lock clean run doctor say voices setup

dev:
	uv sync --extra pi

check: lint typecheck test

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run mypy src

test:
	uv run pytest -q

voice: voices/$(VOICE).onnx

voices/$(VOICE).onnx:
	mkdir -p voices
	curl -fsSL -o $@.json $(VOICE_URL)/$(VOICE).onnx.json
	curl -fsSL -o $@ $(VOICE_URL)/$(VOICE).onnx

# End-to-end tests with the real on-device voice (Groq is mocked).
integration: voice
	LUCY_TEST_VOICE=voices/$(VOICE).onnx uv run pytest -q tests/test_integration.py

# -- on a laptop (dev.toml: laptop mic and speakers, Enter instead of the wing button) -----
# API keys come from GROQ_API_KEY and SPEECHIFY_API_KEY, or a gitignored .env file.
# `make run CONFIG=my.toml` uses another config.
CONFIG := dev.toml
LUCY = uv run lucy --config $(CONFIG)

run: voice
	$(LUCY) run

doctor: voice
	$(LUCY) doctor --listen

say: voice
	$(LUCY) say "$(or $(TEXT),Honk! Hello from your laptop.)"

voices:
	$(LUCY) voices

# Setup mode's settings page with pretend Wi-Fi, at http://127.0.0.1:8080 (Lucy speaks through
# the laptop). It saves to setup-dev.toml, a copy of dev.toml, and API keys to
# .lucy-setup-demo/; both are gitignored. A password of "wrong-password" pretends to fail.
setup: voice
	[ -e setup-dev.toml ] || cp dev.toml setup-dev.toml
	uv run lucy --config setup-dev.toml setup --demo

# Re-resolve every dependency to its newest release that is at least two weeks old
# (exclude-newer in pyproject.toml). uv.lock is universal: it also pins the Pi's aarch64 wheels.
lock:
	uv lock --upgrade

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache dist build
