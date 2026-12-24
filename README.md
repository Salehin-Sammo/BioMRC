# BioMRC — Medical Question Answering with Fine-Tuned BERT

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![BERT](https://img.shields.io/badge/BERT-0A2540?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

Undergraduate research at **Swinburne University of Technology** (Undergraduate Research Program) on fine-tuning transformer models for biomedical / clinical question answering.

## Overview

Can a small language model learn to answer questions from clinical guidelines, and how much of it has to be retrained? This project takes a BERT model already trained on general questions (SQuAD) and trains it further on cpgQA, a public set of questions about clinical practice guidelines.

## Results

Each model answered the same 110 cpgQA test questions. F1 here measures how many token positions the predicted answer shares with the marked one. It is not the standard SQuAD text score.

| Model | Average position F1 | Start and end positions correct |
|---|---|---|
| Trained on SQuAD only | 0.640 | 124 of 220 (56.36%) |
| Answer layer retrained on cpgQA | 0.645 | 124 of 220 (56.36%) |
| Whole model retrained on cpgQA | **0.767** | 156 of 220 (70.91%) |

Retraining the whole model helped. Retraining only the last layer added almost nothing.

The whole-model version lost a little on general questions. Its standard F1 on the SQuAD validation set fell from 88.2 to between 82.5 and 85.3, depending on the checkpoint.

## Limits

- The answer-layer run was meant to be P-tuning. `BERT_CPGQA_P-TUNING.ipynb` passes `model` to the trainer instead of `peft_model`, so the prompts were never trained. The saved checkpoints contain a retrained answer layer and no prompts.
- That notebook's SQuAD scores (18 to 25) aren't valid. The answer layer didn't load from the checkpoints and was reset to random values.
- The two training runs also used different settings. The whole-model run had a maximum length of 512 and a batch size of 16. The answer-layer run had 492 and 24.
- The notebooks search the question as well as the guideline when marking the correct answer. In 8 of the 110 test questions the marked position lands in the question. All three rows share this error.
- The 110 test questions were also used to choose which checkpoint to keep, so no untouched test set remains. Each figure comes from one run.
- LoRA and P-tuning were also tried on other question sets. Those notebooks have no scores reliable enough to report.
- No planned comparison of layer freezing was recorded. Compute savings weren't measured.

## Approach

- **Starting model:** [`csarron/bert-base-uncased-squad-v1`](https://huggingface.co/csarron/bert-base-uncased-squad-v1)
- **Data:** [`legacy107/cpgQA`](https://huggingface.co/datasets/legacy107/cpgQA), with 987 training and 110 test questions
- **Training:** three epochs at a learning rate of 5e-5

## Repository

| Path | Description |
|---|---|
| `Colab Notebooks/BERT_CPGQA.ipynb` | SQuAD-only and whole-model results |
| `Colab Notebooks/BERT_CPGQA_P-TUNING.ipynb` | Answer-layer result |
| `Colab Notebooks/` (other files) | Earlier experiments on SQuAD 2.0 and MedMCQA |
| `BERT_Finetuned-CPGQA-SQuAD/` | Model configuration and tokeniser files, without the trained weights |
| `Fortnightly Reports/` | Progress reports written during the project |
| `Website/` | Small demo with a FastAPI server, which needs the trained weights to run |

## Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `PEFT` · `FastAPI` · `Jupyter`
