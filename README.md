# Colloquial Kannada LLM

A parameter-efficient fine-tuning project focused on adapting an existing Kannada language model for conversational Kannada.

## Overview

This project explores whether LoRA fine-tuning can improve the conversational behaviour of Kalike d16, a Kannada language model.

The work includes dataset preprocessing, custom LoRA implementation, model training, and baseline-versus-fine-tuned evaluation.

## Base Model

- Model: Kalike d16
- Architecture: Decoder-only Transformer
- Parameters: Approximately 537 million
- Vocabulary: 32,768 tokens
- Framework: PyTorch

## Dataset

Dataset: `kumar2235/kannada-sft-instruction-pool`

Selected categories:
- Behavior
- Multiturn conversations
- Code-mixed Kannada

Preprocessed training examples: 22,957  
Validation examples: 671

Dataset license: CC BY-SA 4.0. Refer to the original dataset card for attribution and licensing requirements.

## Methodology

1. Dataset preprocessing and cleaning.
2. Kannada-specific tokenization.
3. Custom LoRA implementation.
4. Parameter-efficient fine-tuning.
5. Baseline and fine-tuned model comparison.

### LoRA Configuration

- Rank: 4
- Alpha: 8
- Dropout: 0.05
- Trainable parameters: 1,179,648
- Training steps: 100

## Preliminary Results

| Metric | Original Model | Fine-tuned Model |
|---|---:|---:|
| Validation loss | 8.4088 | 5.4406 |

Validation loss decreased by approximately 35.3%.

Qualitative evaluation on 20 conversational prompts showed mixed results. The fine-tuned model demonstrated improvements in some responses but continued to exhibit repetition, generic responses, and contextual errors.

These results are preliminary and do not establish consistent improvement in conversational quality.

## Repository Structure

```text
Colloquial-Kannada-LLM/
├── src/
│   ├── encode_dataset.py
│   ├── inference.py
│   ├── lora.py
│   ├── model_loader.py
│   ├── prepare_dataset.py
│   ├── run_baseline.py
│   ├── test_lora.py
│   ├── tokenizer.py
│   ├── train.py
│   └── train_lora.py
├── nanochat/
├── kalike_tokenizer/
├── kalike_baseline_evaluation_20.csv
├── .gitignore
└── README.md
```

## Requirements

- Python
- PyTorch
- NumPy
- tiktoken
- safetensors

## Limitations

- Fine-tuning was conducted for 100 steps as an initial experiment.
- Conversational quality requires further improvement.
- Kannada linguistic quality requires evaluation by fluent Kannada speakers.
- Local inference and deployment are planned next steps.

## Acknowledgements

- Kalike Kannada model by Suhas Bhairav.
- Nanochat by Andrej Karpathy.
- Kannada SFT Instruction Pool dataset contributors.