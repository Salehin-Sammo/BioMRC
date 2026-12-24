# BioMRC: Medical Question Answering with Fine-Tuned BERT

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![BERT](https://img.shields.io/badge/BERT-0A2540?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

Undergraduate research at **Swinburne University of Technology** (Undergraduate Research Program) on fine-tuning transformer models for biomedical / clinical question answering.

## Overview

The model reads a passage from a clinical practice guideline and marks the words that answer a question. This project starts from a BERT model already trained on general questions (SQuAD) and measures how much it improves after fine-tuning on guideline questions (cpgQA).

## Results

Scores on the 110 cpgQA test questions, taken from the outputs saved in the notebooks:

| Run | Average F1 | Start and end positions correct | Notebook |
|---|---|---|---|
| No medical training (baseline) | 0.640 | 124 of 220 (56.4%) | [`BERT_CPGQA`](Colab%20Notebooks/BERT_CPGQA.ipynb) |
| **Full fine-tuning** | **0.767** | 156 of 220 (70.9%) | [`BERT_CPGQA`](Colab%20Notebooks/BERT_CPGQA.ipynb) |
| Labelled P-tuning, but see Limits | 0.645 | 124 of 220 (56.4%) | [`BERT_CPGQA_P-TUNING`](Colab%20Notebooks/BERT_CPGQA_P-TUNING.ipynb) |

This F1 runs from 0 to 1. It measures how far the stretch of text the model marked overlaps with the reference answer, counted in BERT tokens.

Full fine-tuning made the model worse on general questions. On the SQuAD v1 validation set, which has its own F1 out of 100, it scored 88.2 before training and between 82.5 and 85.3 across the three saved checkpoints.

## Limits

- **Eleven of the 110 test answers were marked in the wrong place or missed.** The notebooks look for each answer's position in the question before the passage, so eight landed in the question. The other three were cut off by the 512-token limit. In the training data, 92 of the 987 answers went wrong too, mostly in the same ways. The model may have learned some of these errors, so the gain from 0.640 to 0.767 could be overstated.
- **The P-tuning run didn't test P-tuning.** The notebook builds a P-tuning model and then gives the trainer the BERT model inside it. The prompts were never trained or used. Only the final answer layer changed, so 0.645 says nothing about how well P-tuning works. The low SQuAD scores in that notebook don't count against it either, because the answer layer was reset to random values when the checkpoints were loaded.
- **There was no separate validation set.** The 110 test questions were also used to choose which checkpoint to keep. The settings also kept the one with the highest loss instead of the lowest.
- **The test is small.** Each result is one run on 110 questions with one base model.

## Approach

- **Base model**: [`csarron/bert-base-uncased-squad-v1`](https://huggingface.co/csarron/bert-base-uncased-squad-v1), which is BERT fine-tuned on SQuAD v1.
- **Data**: [cpgQA](https://huggingface.co/datasets/legacy107/cpgQA), with 987 training questions and 110 test questions.
- **Full fine-tuning**: three epochs, batch size 16 and a learning rate of 5e-5.
- **Earlier experiments**: other notebooks start from plain BERT and try LoRA on SQuAD v2 and MedMCQA, then P-tuning on SQuAD v2. Their scores can't be compared with the results above.

## Repository

| Path | Description |
|---|---|
| `BERT_Finetuned-CPGQA-SQuAD/` | Tokeniser and config files. The trained weights aren't included |
| `Colab Notebooks/` | Training and evaluation notebooks |
| `Fortnightly Reports/` | Research progress reports |
| `Website/` | Demo page and FastAPI server. They need the trained weights to run |

## Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `BERT` · `LoRA` · `SQuAD` · `Jupyter`
