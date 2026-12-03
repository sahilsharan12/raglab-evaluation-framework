# RAGLab contributor instructions

- Use the existing Python 3.12 virtual environment through uv. Keep dependency changes in sync with uv.lock.
- Read PROJECT_STATUS.md and ARCHITECTURE.md before extending the framework.
- Keep pipeline stages independently testable and use the shared schemas at stage boundaries.
- Check changes with Ruff and the default pytest suite. Use mocked HTTP there and keep live Ollama tests in tests/smoke.
- Use existing local models for smoke tests. Keep model weights, secrets, local environment inventory, and generated outputs out of Git.
