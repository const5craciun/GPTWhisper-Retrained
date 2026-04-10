# Fine-Tuning Whisper ASR for Danish Speech Recognition

This project focuses on fine-tuning OpenAI's Whisper Automatic Speech Recognition (ASR) model for Danish language using the FT SPEECH corpus. The model's performance is evaluated both in-domain using the FT-dataset and on Danish Common Voice benchmark datasets. Additionally, we assess the model's performance on Common Voice datasets from languages with varying phonological similarities to Danish.

## Project Structure

```
project/
├── project_utils/
│   ├── config.py        # Configuration settings
│   ├── eda.py           # Exploratory Data Analysis utilities
│   └── utils.py         # Testing utilities
├── finetune/            # Fine-tuning scripts
├── notebooks/           # Jupyter notebooks for exploration and analysis
├── lang2vec_results/    # Danish phonological similarity test results
└── testing/             # Test results for all languages
```