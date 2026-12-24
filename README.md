# Borrowed Watch

### Investigating Selective Information Correction in LLM Post-Training

An experimental research project exploring how language models can learn
to correct inaccurate information while preserving valid, independent
information through preference optimization and reinforcement learning.

## Research Motivation

When users correct information stored across multiple interconnected
sources, language models must determine which records are affected,
which records depend on them, and which records should remain unchanged.

For example, imagine a user lends their smartwatch to a friend.
The resulting activity data is synchronized across multiple applications,
while their phone independently records legitimate activity.

Can a language model correctly remove the borrowed activity while
preserving the user's original information?

## Research Questions

- Can supervised fine-tuning teach selective information correction?
- How does Direct Preference Optimization (DPO) influence unnecessary edits?
- Can models distinguish independent records from dependent records?
- How can reward functions discourage unintended modifications?
- Do learned behaviors generalize to unseen data relationships?
- How does preference data construction influence model reliability?

## Research Methodology

The project investigates multiple stages of LLM post-training through
controlled, reproducible experiments.

| Research Area | Focus |
|---|---|
| Dataset Engineering | Synthetic records and dependency relationships |
| Supervised Fine-Tuning | Learning correct editing behavior |
| Preference Optimization | DPO and length-normalized DPO |
| Reinforcement Learning | Reward modeling and policy optimization |
| Evaluation | Counterfactual testing and failure analysis |
| Distributed Systems | Training scalability and rollout efficiency |

## Evaluation Metrics

- Exact Match Accuracy
- Unnecessary Removal Rate
- Incorrect Preservation Rate
- Complete Family Accuracy
- Output Validity
- Reward Exploitation Rate
- Generalization to Unseen Scenarios

## Preliminary Experiments

An initial AI-assisted pilot using a small transformer implemented
from scratch in NumPy evaluated three training configurations
across five random seeds.

| Training Method | Correct Responses | Invalid Responses |
|---|---:|---:|
| Supervised Training | 504/960 | 0 |
| Match-only DPO | 478/960 | 4 |
| Balanced DPO | 502/960 | 8 |

Balanced DPO reduced errors on cases requiring no modification
but introduced additional formatting failures.

These findings motivate further investigation into preference
construction, behavioral trade-offs and model reliability.

## Technology Stack

### Implemented

- Python
- NumPy
- Custom Transformer Architecture
- Direct Preference Optimization
- Automated Evaluation Framework

### Planned

- PyTorch
- Hugging Face Transformers
- PEFT / LoRA
- TRL
- Ray
- SGLang
- CUDA
- Distributed Data Parallel (DDP)
- Fully Sharded Data Parallel (FSDP)

## Research Roadmap

- [x] Synthetic dataset generation
- [x] Counterfactual evaluation framework
- [x] Transformer implementation from scratch
- [x] Initial preference optimization experiments
- [ ] Pretrained language model fine-tuning
- [ ] Length-normalized preference optimization
- [ ] Reinforcement learning experiments
- [ ] Distributed training and inference
- [ ] Generalization and ablation studies
- [ ] Independent replication and research report

## Reproducibility

The experimental protocols, training and evaluation scripts, tests,
model checkpoints and raw experimental outputs are forthcoming.

Once the code is available, run the initial evaluation from the repository root.

```sh
python audit.py
```

Run the automated tests from the same directory.

```sh
python -m unittest discover -v
```

## Research Status

Active research and experimentation.

The current experiments use synthetic data and a small symbolic
transformer. Further experiments will investigate pretrained language
models and more complex information dependencies.

## Disclaimer

This is an independent research project using synthetic data.
No real patient information is used. The project makes no claims
of clinical validation or affiliation with any organization.
