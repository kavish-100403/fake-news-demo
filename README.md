# Fake News Detection: live demo

A small Streamlit app that scores news text with three neural networks (CNN, LSTM and BiLSTM) and averages their scores into one verdict.

This repository holds only what the demo needs. The training code, evaluation and full history are in [Explainable-Fake-News-Detection](https://github.com/kavish-100403/Explainable-Fake-News-Detection).

## Results on unseen sources

Tested on 8,818 articles from 10 news outlets and 62 unreliable sites that were never used in training.

| | Correct |
|---|---|
| Real articles | 87.6% |
| Fake articles | 91.5% |
| Balanced accuracy | 89.5% |

## What it cannot do

- It judges writing style and topic. It does not check facts, so a verdict is not proof.
- About 1 in 8 real articles from new outlets is labelled fake.
- Short texts are unreliable, because the models were trained on full articles.

## Run it locally

Needs Python 3.12.

```bash
pip install -r requirements.txt
streamlit run web_interface.py
```

The source check is optional and hidden by default. It appears when a `GROQ_API_KEY` environment variable is set, and it then sends the text to the Groq API.
