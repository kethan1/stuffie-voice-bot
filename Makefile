VOICE := en_US-lessac-medium
VOICE_URL := https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium

.PHONY: dev check lint typecheck test integration voice lock clean run doctor say play voices setup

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

# -- on a laptop (dev.toml: laptop audio, Enter for the wing button) ----------------------
# API keys: GROQ_API_KEY and SPEECHIFY_API_KEY, or a gitignored .env. Override: CONFIG=my.toml
CONFIG := dev.toml
LUCY = uv run lucy --config $(CONFIG)

run: voice
	$(LUCY) run

doctor: voice
	$(LUCY) doctor --listen

say: voice
	$(LUCY) say "$(or $(TEXT),Honk! Hello from your laptop.)"

play:
	$(LUCY) play "$(SONG)"

voices:
	$(LUCY) voices

# Settings page with pretend Wi-Fi at http://127.0.0.1:8080. Saves to setup-dev.toml and
# .lucy-setup-demo/ (both gitignored). The password "wrong-password" pretends to fail.
setup: voice
	[ -e setup-dev.toml ] || cp dev.toml setup-dev.toml
	uv run lucy --config setup-dev.toml setup --demo

# Upgrade to the newest releases at least two weeks old (exclude-newer in pyproject.toml).
# uv.lock is universal, so it also pins the Pi's aarch64 wheels.
lock:
	uv lock --upgrade

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache dist build
