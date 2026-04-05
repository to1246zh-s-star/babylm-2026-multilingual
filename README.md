# Sample-Efficient Multilingual Language Modeling (EMNLP 2026 BabyLM)

This repository contains the official implementation for our submission to the EMNLP 2026 BabyLM Challenge (Multilingual Track). We propose a **Dual-Innovation** architecture to tackle the strict 100M-token budget and parameter constraints.

## 🚀 Key Innovations

* **Tokenizer Optimization:** A custom **Regex-Guided BBPE** designed from scratch to completely eliminate cross-lingual toxic tokens and minimize token fertility for Chinese and Dutch, adhering strictly to the official Byte Premium rules.
* **Architecture Surgery:** A modified `LlamaModel` incorporating **Attention Residuals** to resolve the PreNorm representation dilution issue in deep layers for parameter-efficient models.

## 📁 Repository Structure
* `src/tokenizer/`: Scripts for building and training the Regex-Guided BBPE.
* `src/model/`: PyTorch implementation of the Attention Residual Block.
* `data/`: Scripts to mix the 100M custom dataset from BabyBabelLM.

## 🛠️ Quick Start
(Instructions for environment setup and training will be added here.)
