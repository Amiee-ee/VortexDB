# Contributing

Thank you for contributing. This document describes the repository's expectations for contributions and coding standards.

## Guidelines

- Please open issues for bugs and feature requests before submitting large changes.
- Use feature branches named `feature/<short-description>` or `fix/<short-description>`.
- Keep pull requests small and focused. Include a clear description and testing steps.

## Standards

- Use C++14 for maximum compatibility with this solution. New code should compile with the project's VS2022 configuration.
- Follow the project's `.editorconfig`: 4 spaces indentation, UTF-8, LF line endings, no trailing whitespace.
- Prefer clear, self-documenting names. Use `snake_case` for files and `CamelCase` for types/classes.

## Build and Test

- The project targets Visual Studio 2022. Open the solution `.sln` and build.
- Add unit tests under `tests/` and ensure they run on CI.

## Code Style

- Keep functions short and focused. Document non-obvious behavior with comments.
- Use RAII for resource management. Avoid raw owning pointers when possible.

## Commit Message

- Use imperative mood, short summary in first line (max 72 chars), optional body. Example:

  Add HNSW basic implementation

## Branching and Pull Requests

- Branch from `main` and target `main` for PRs. Use descriptive PR titles and link related issues.

## Running Tests

- Tests should be runnable locally. Describe how to run them in the PR description.

---

If you have questions about these rules, open an issue to discuss.
