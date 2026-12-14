# Makefile
.PHONY: build release clean fmt check test doc help tasks clippy publish publish-dry-run

default: help
CARGO_CMD=/usr/bin/env cargo
# cargo-sweep (cargo install cargo-sweep), when installed, deletes whatever an older build
# left in target/ that this build didn't use, so only fresh release artifacts remain.
SWEEP := $(shell command -v cargo-sweep >/dev/null 2>&1 && echo cargo sweep)

# ----------------------------------------------------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------------------------------------------------

# Default target (ensures formatting before building)
build: fmt ## Build the workspace in release mode (runs fmt first), then sweep stale artifacts
	$(if $(SWEEP),$(SWEEP) --stamp)
	${CARGO_CMD} build --workspace --release
	$(if $(SWEEP),$(SWEEP) --file)

# Full release process (ensures everything runs in the correct order)
release: fmt check clippy build test doc ## Perform a full release (fmt, check, clippy, build, test, doc)

# Format the code
fmt: ## Format the code using cargo fmt
	${CARGO_CMD} fmt

# Check for errors without building
check: ## Run cargo check --release to analyze the code without compiling
	${CARGO_CMD} check --release --workspace

# Strict linter, fails on warnings and suggests fixes
clippy: ## Run clippy across the workspace and fail on warnings
	${CARGO_CMD} fmt
	${CARGO_CMD} clippy --release --workspace --all-targets --all-features -- -D warnings

# Run tests
test: ## Run tests using cargo test --release
	${CARGO_CMD} test --release --workspace --all-features
	${CARGO_CMD} test --release -p cloudllm_mcp --no-default-features

# Generate documentation
doc: ## Generate project documentation using cargo doc --release
	${CARGO_CMD} doc --release --workspace --all-features

# Publish workspace crates to crates.io in dependency order
publish: ## Publish cloudllm_mcp then cloudllm to crates.io
	${CARGO_CMD} publish -p cloudllm_mcp
	${CARGO_CMD} publish -p cloudllm

# Dry-run workspace publish in dependency order
publish-dry-run: ## Dry-run publish for cloudllm_mcp then cloudllm
	${CARGO_CMD} publish -p cloudllm_mcp --dry-run
	${CARGO_CMD} publish -p cloudllm --dry-run

# Clean build artifacts
clean: ## Remove build artifacts using cargo clean
	${CARGO_CMD} clean

# Show all available tasks
help tasks: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
