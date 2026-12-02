<div align="center">

# 🧠 Swarm-Deep-Analyzer

**Stateless Multi-Agent Reasoning Engine**

[English](README.md) | [中文](README_zh.md)

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python)
![OpenAI](https://img.shields.io/badge/OpenAI-Swarm-2ea44f?style=for-the-badge&logo=openai)
![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/status-Experimental-orange?style=for-the-badge)
[![CI](https://github.com/hnuDeng/Swarm-Deep-Analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/hnuDeng/Swarm-Deep-Analyzer/actions/workflows/ci.yml)

A highly customized, long-context reasoning system built purely on [OpenAI's Swarm](https://github.com/openai/swarm) framework. This project minimizes local boilerplate code and completely shifts the cognitive load and routing logic to the LLM's native multi-step reasoning capabilities.

</div>

---

## 📑 Table of Contents

- [📖 Project Abstract](#-project-abstract)
- [✨ Key Features](#-key-features)
- [🏗 System Architecture & Topology](#-system-architecture--topology)
- [⚠️ The Token Consumption Paradigm](#️-the-token-consumption-paradigm)
- [⚙️ Installation & Setup](#️-installation--setup)
- [🚀 Execution](#-execution)
- [💡 Primary Use Cases](#-primary-use-cases)
- [💻 API Usage](#-api-usage)
- [📁 Project Structure](#-project-structure)
- [🧪 Running Tests](#-running-tests)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## 📖 Project Abstract

In complex domains such as deep logical auditing and long-document natural language processing (NLP), traditional single-prompt LLM calls frequently suffer from hallucination and "lost-in-the-middle" memory degradation. 

**Swarm-Deep-Analyzer** orchestrates a specialized network of agents using **Stateless Context Handoff**. The input and accumulated conversation are passed between agents for successive analysis and review. Model outputs can still contain errors; validate findings against the original material before applying recommendations.

## ✨ Key Features

- **Stateless Context Handoff**: Passes full raw context and CoT history between agents without relying on RAG chunking.
- **Sequential Tri-Node Topology**: `Extractor` ➡️ `Analyzer` ➡️ `Reviewer` for precise logical auditing.
- **High-Fidelity Long-Context Analysis**: Designed for massive text processing, such as full source code or multi-page journals.
- **Batch Processing & Caching**: Analyze entire directories recursively, with built-in caching for efficiency.
- **Extensible Framework**: Easy to define custom agents, handoff rules, and integrate into larger Python applications.

## 🏗 System Architecture & Topology

The framework currently implements a three-node sequential reasoning pipeline:

| Agent Node | Core Responsibility | Input | Output / Action |
| :--- | :--- | :--- | :--- |
| **1. Extractor** | Parses raw, massive inputs and extracts structural metadata. | Raw codebases or bulk academic text. | Triggers handoff to Analyzer with structured context. |
| **2. Analyzer** | The core inference engine. Applies rigorous CoT logic to identify flaws or patterns. | Extractor's output + Original Text. | Triggers handoff to Reviewer with a detailed vulnerability/sentiment hypothesis. |
| **3. Reviewer** | Cross-validates the Analyzer's findings against baseline constraints. | Full trajectory from Extractor & Analyzer. | Generates the final structured JSON remediation report. |

## ⚠️ The Token Consumption Paradigm

> **Note:** Why High API Limits are Required

Each model call receives the accumulated conversation, so later turns resend earlier input and outputs:

* **Step 1:** Extractor processes `T` tokens.
* **Step 2:** Analyzer receives `T` + Extractor's output (`E`), consuming `T + E` tokens.
* **Step 3:** Reviewer receives `T + E` + Analyzer's output (`A`), consuming `T + E + A` tokens.

For these three calls, input usage totals approximately `3T + 2E + A`, plus instructions and tool messages. Actual usage and cost depend on input size, model, output length, and handoffs. Use `--max-turns` to limit the run and check your API usage when processing large batches.

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or higher
- An OpenAI API key with sufficient rate limits

### Install

```bash
# Clone the repository
git clone https://github.com/hnuDeng/Swarm-Deep-Analyzer.git
cd Swarm-Deep-Analyzer

# Install in development mode
pip install -e ".[dev]"
```

### Configure API Key

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# Or on Windows PowerShell
$env:OPENAI_API_KEY = "sk-your-key-here"
```

## 🚀 Execution

### Resumable document analysis

Run `python -m swarm.workflow demo --output .swarm-workflows` for a synthetic text document, a SQLite attempt ledger, and HTML and JSON reports. The demonstration compares one and three stages, cache reuse, recovery and simulated failures without a network or API key. See the [document workflow guide](docs/document-workflows.md) for local file input, workflow JSON, and resuming a run.

### Offline replay comparison

With the project's Python dependencies already available, run `python -m offline_comparison` from the repository root. This needs no API key, makes no network calls, and does not read or write the online analysis cache. It prints JSON for two hand-labeled synthetic cases in [offline_cases.json](swarm/resources/offline_cases.json). Each case runs the same input through a single agent and through the existing Extractor → Analyzer → Reviewer handoffs using `Swarm.run`. The output records the actual stage sequence, provider call count, and validated structured report; invalid reports, incomplete handoffs, and provider errors fail the command.

The provider responses are fixed local fixtures, not model predictions. This replay validates the comparison harness only and cannot establish real LLM accuracy, quality, token usage, cost, or latency. These measurements are `null` in the output. For a future real-model experiment, use the [recording template](offline_results_template.md) and independently record the source and conditions for each measurement.

### Quick Start (built-in sample)

```bash
python main.py
```

<details>
<summary><strong>More Execution Commands (Click to expand)</strong></summary>

### Analyze a File

```bash
python main.py --file path/to/your/document.txt
```

### Analyze Inline Text

```bash
python main.py --text "Your text to analyze goes here..."
```

### Save Report to File

```bash
python main.py --file input.txt --output report.json
```

### Advanced Modes

```bash
# Enable Debug Logging
python main.py --debug

# Enable Streaming Output
python main.py --stream

# Interactive Demo Loop
python main.py --demo
```
</details>

### 📦 Batch Processing

Analyze multiple files at once:

```bash
# Analyze all Python files in src/ directory
python main.py --batch ./src --pattern "*.py"

# Analyze with custom file size limit
python main.py --batch ./docs --pattern "*.md" --max-size 50000

# Save batch results to directory
python main.py --batch ./src --output ./reports

# Use a cheaper model for batch runs
python main.py --batch ./src --model gpt-4o-mini
```

Batch mode recursively finds matching files, analyzes each one, and optionally saves individual reports plus a summary JSON.

<details>
<summary><strong>All CLI Options</strong></summary>

| Flag | Description | Default |
|------|-------------|---------|
| `--file`, `-f` | Path to input text file | None (uses built-in sample) |
| `--text`, `-t` | Inline text to analyze | None |
| `--batch`, `-b` | Directory path for batch processing | None |
| `--pattern`, `-p` | File pattern for batch mode | `*.py` |
| `--max-size` | Max file size in bytes for batch mode | `100000` |
| `--demo` | Launch interactive REPL | `False` |
| `--debug` | Enable verbose token handoff logging | `False` |
| `--max-turns` | Maximum agent conversation turns | `10` |
| `--output`, `-o` | Save final report to file/directory | None |
| `--stream` | Enable streaming output | `False` |
| `--model` | Override model for all agents | None (uses agent default) |
| `--workers` | Number of concurrent workers for batch processing | `5` |
| `--max-retries`| Max retries for OpenAI API calls | `3` |
| `--cache-dir` | Directory to store cached analysis results | `.swarm_cache` |
| `--no-cache` | Disable caching and force re-analysis | `False` |

Cached results are scoped to the input, effective agent models, turn limit, prompts, and handoff tool names. Changing these settings triggers a new analysis. Cached responses preserve messages and context; writes use atomic replacement so parallel workers cannot expose a partially written result. Corrupt or unavailable caches fall back to analysis. Dynamic callable prompts bypass caching. Older cache files are ignored; `--no-cache` bypasses both reads and writes.

The cache contains input-derived reports and conversation messages in plain text. Choose an appropriate `--cache-dir` for sensitive inputs, or use `--no-cache`. The default `.swarm_cache/` is excluded from Git.

</details>

## 💡 Primary Use Cases

### 1. Algorithmic Complexity & Underlying Data Structure Auditing
Traditional static analysis fails on custom data structures. This agent network reads full source code files (C++/Python) dealing with complex structures (e.g., segment trees, disjoint set unions, skew heaps). It traces pointer arithmetic and recursive depth to identify memory management flaws and algorithm complexity bottlenecks that standard tools miss.

### 2. NLP: Long-Document Sentiment Evolution Analysis
The system is optimized for tracking public sentiment shifts across massive datasets (e.g., analyzing regional tourism booms and topic evolution). The Extractor aggregates raw sociological data, the Analyzer maps sentiment trajectories, and the Reviewer compiles the findings into an academic-ready format suitable for SCI/SSCI research methodologies.

## 💻 API Usage

You can also use the framework programmatically:

```python
from swarm import Swarm, Agent
from agents import extractor_agent, analyzer_agent, reviewer_agent

client = Swarm()

# Run the full pipeline
response = client.run(
    agent=extractor_agent,
    messages=[{"role": "user", "content": "Your text here..."}],
    debug=True,
    max_turns=6,
)

print(response.messages[-1]["content"])
```

<details>
<summary><strong>Advanced API Examples</strong></summary>

### Custom Agent Example

```python
from swarm import Swarm, Agent

def transfer_to_expert():
    return expert_agent

triage_agent = Agent(
    name="Triage",
    instructions="Route the user to the right expert.",
    functions=[transfer_to_expert],
)

expert_agent = Agent(
    name="Expert",
    instructions="You are a domain expert. Answer the user's question.",
)

client = Swarm()
response = client.run(
    agent=triage_agent,
    messages=[{"role": "user", "content": "I need help with segment trees."}],
)
```

### Structured Output Parsing

The pipeline output can be parsed into typed Pydantic models:

```python
from swarm import Swarm, Agent, AnalysisReport
from swarm.util import extract_json

client = Swarm()
response = client.run(agent=extractor_agent, messages=[...])
raw = response.messages[-1]["content"]

# Parse JSON from potentially markdown-wrapped output
data = extract_json(raw)
if data:
    report = AnalysisReport(**data)
    print(f"Issues: {report.total_issues}")
    print(f"Critical: {report.critical_count}")
    for issue in report.issues:
        print(f"  [{issue.severity}] {issue.description}")
```

</details>

## 📁 Project Structure

<details>
<summary><strong>View Directory Tree</strong></summary>

```text
Swarm-Deep-Analyzer/
├── main.py                  # Entry point with CLI argument parsing
├── agents.py                # Agent definitions (Extractor, Analyzer, Reviewer)
├── swarm/resources/         # System prompts for each agent and replay cases
├── pyproject.toml           # Build configuration and dependencies
├── LICENSE                  # MIT License
├── .gitignore               # Git ignore rules
├── .pre-commit-config.yaml  # Pre-commit hook configuration
├── swarm/                   # Core Swarm framework
│   ├── core.py              # Swarm class (run, streaming, tool handling)
│   ├── types.py             # Agent, Response, Result type definitions
│   └── ...
├── tests/                   # Test suite
└── examples/                # Example applications
```

</details>

## 🧪 Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run with coverage (if pytest-cov is installed)
pytest --cov=swarm --cov=agents --cov=main
```

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check [issues page](https://github.com/hnuDeng/Swarm-Deep-Analyzer/issues). 
If you find this project helpful, please give it a ⭐️!

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

---
<div align="center">
Made with ❤️ by <a href="https://github.com/hnuDeng">Deng</a>
</div>
