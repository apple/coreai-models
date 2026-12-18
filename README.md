# Core AI Models

Model export recipes, Python primitives, and Swift runtime utilities for building on-device AI with [Core AI](https://developer.apple.com/documentation/coreai).

The main components include:

- **Model export** — Recipes to export popular open source models from Hugging Face and other sources to Core AI format.
- **Reusable primitives** — Python building blocks for authoring custom Core AI models in PyTorch.
- **Runtime utilities** — Swift package built on top of Core AI framework to run models on macOS and iOS.
- **Skills** — Plugins to help coding agents leverage Core AI effectively.

| Directory | What's inside                                                                               |
| --------- | ------------------------------------------------------------------------------------------- |
| `models/` | Model catalog with README and export recipes.                                               |
| `python/` | Python primitives for authoring and utilities for exporting models.                         |
| `swift/`  | Swift package (`coreai-models`): runtime utilities to integrate Core AI models in your app. |
| `skills/` | Pluggable skills that enable coding agents to leverage Core AI more effectively.            |

## Requirements

If you haven't installed `uv`, install it by

```bash
brew install uv
```

or

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Once installed successfully, refer to the README.md for each model or family of models, in `models` folder for their exporting recipe.

## Requirements (running and app integration)

- **macOS and iOS 27.0+**

- **Xcode 27.0+**

For iOS, select a physical device or the generic iOS device destination in Xcode.
The iOS Simulator SDK in Xcode 27.2 lacks the Core AI framework, so a Simulator
build can fail with `no such module 'CoreAI'` even before inference runs
([#49](https://github.com/apple/coreai-models/issues/49)).

Core AI models are exported as standalone `.aimodel` files for integration into apps via the Core AI framework.

Some models require additional resources. Language models require a tokenizer, for instance, and diffusion models run multiple models in sequence as part of a single pipeline. For these cases, export recipes in this repo produce a resource folder containing one or more `.aimodel` files alongside any required resources. The Swift package in this repo provides runtime utilities for integrating these into an app.

Command line interface (CLI) tools are also included for running exported models directly on a Mac (requires Xcode 27.0+). See each model's README for available tools and example invocations.

## Explore supported models

Find supported models by

```bash
git clone https://github.com/apple/coreai-models.git && cd coreai-models
uv run coreai.model.registry --list-models
```

Run `uv run coreai.model.registry --help` for details.

## Agent Skills

This repo includes a plugin with skills to enable coding agents to use Core AI like an expert.

### Available skills

| Skill                           | Description                                                                                                                                                                                                        |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `working-with-coreai`           | End-to-end workflow for deploying PyTorch models on Apple silicon, covering export with `coreai-torch` and running with the Core AI runtime.                                                                       |
| `model-authoring`               | Empirical rules for authoring PyTorch models for on-device execution on Apple platforms, covering BC1S layout, op compatibility, KV cache patterns, precision rules, MoE, and common issues.                       |
| `model-compression-exploration` | Systematically explore weight compression configurations (quantization and palettization) for a PyTorch model using `coreai-opt`.                                                                                  |
| `auditing-helper-reuse`         | Before a large model-export change becomes a PR, find helpers it re-implements (RoPE, norms, MLPs, attention and masks, loaders, export boilerplate) and reuse them only where the exported graph stays identical. |

### Install

Installation differs depending on your coding agent of choice.

#### Claude Code

Register the marketplace:

```shell
/plugin marketplace add git@github.com:apple/coreai-models.git
```

Alternatively, register the marketplace from a local git checkout:

```shell
/plugin marketplace add /path/to/coreai-models
```

Install the plugin:

```shell
/plugin install coreai-skills@coreai-models
```

#### Codex CLI

Register the marketplace:

```shell
codex plugin marketplace add https://github.com/apple/coreai-models
```

Alternatively, register the marketplace from a local git checkout:

```shell
codex plugin marketplace add /path/to/coreai-models
```

Launch Codex in your workspace:

```shell
codex
```

Install the plugin through the interactive browser: once the Codex session is
active in your terminal, open the plugin manager by typing `/plugins`, locate the
`coreai-models` marketplace tab (use your arrow keys or the built-in search),
select `coreai-skills`, and choose Install.

#### Gemini CLI

Install the extension from a local directory:

```shell
gemini extensions install /path/to/coreai-models/skills
```

#### OpenCode

Install the skills using the [Skills CLI](https://github.com/vercel-labs/skills)
(requires Node.js 22.20+):

```shell
npx skills add apple/coreai-models --agent opencode --skill '*' --global
```

Omit `--global` to install in the current project.

Once installed, the skills activate automatically based on your task context,
or you can invoke them explicitly.

## Contributing

We welcome bug fixes, new models, documentation and test improvements within a
defined scope. Read
[CONTRIBUTING.md](https://github.com/apple/coreai-models/blob/main/CONTRIBUTING.md)
before you open a pull request.
Report bugs and request models through the
[issue templates](https://github.com/apple/coreai-models/issues/new/choose).

## Support

- [GitHub Issues](../../issues) — Feedback, bug reports, and feature requests

## License

This project is licensed under the [BSD 3-Clause License](LICENSE).
