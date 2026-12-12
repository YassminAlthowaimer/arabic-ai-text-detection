# Detection of AI-Generated Arabic Text: A Data Mining Approach

**Course:** MSIS-822 — Advanced Data Analytic Techniques  
**Project:** Final Course Graduation Project  
**Student:** ياسمين يوسف جعفر آل ثويمر (Roster No. 22, female section)

## Overview

This project investigates the detection of AI-generated Arabic research abstracts using natural language processing (NLP), stylometric analysis and supervised machine learning. The objective is binary classification: human-written text (0) or AI-generated text (1).

The study compares four assigned stylometric features, TF-IDF representations and contextual sentence embeddings derived from a multilingual BERT-based encoder.

## Dataset

Source: [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts).

The dataset includes original human-written abstracts and generated variants from ALLaM, Jais, Llama and OpenAI across three generation methods: `by_polishing`, `from_title` and `from_title_and_content`.

After removing invalid texts, conflicting labels and normalized duplicates, the final dataset contains 36,478 texts.

| Split | Human-written | AI-generated | Total |
| --- | ---: | ---: | ---: |
| Training | 2,070 | 23,459 | 25,529 |
| Validation | 443 | 5,015 | 5,458 |
| Test | 447 | 5,044 | 5,491 |
| **Total** | **2,960** | **33,518** | **36,478** |

The data are imbalanced (8.11% human-written and 91.89% AI-generated). Related abstracts are grouped before splitting to reduce data leakage. Class weighting is used during model training.

## Methodology

1. **Data acquisition and exploration:** Load the dataset, examine its structure, check missing values and duplicates, and establish the class distribution.
2. **Arabic preprocessing and EDA:** Normalize Arabic text, remove diacritics and stop words, apply ISRI stemming, and compare linguistic statistics, word clouds and n-grams. Original texts are retained for stylometric extraction.
3. **Feature engineering:** Extract the four assigned features, construct word unigram and bigram TF-IDF representations, and generate contextual embeddings. Fit TF-IDF and feature scaling on training data only.
4. **Model training and evaluation:** Train logistic regression, linear SVM, random forest and a feedforward neural network using BERT-derived embeddings. Select models using validation F1 and evaluate on the held-out test set.
5. **Analysis and interpretation:** Compare model performance, examine feature importance, analyze classification errors and save results for reporting.

### Assigned stylometric features

| ID | Feature | Implementation |
| ---: | --- | --- |
| 22 | Entropy of Word Frequencies | Shannon entropy of word frequencies in bits |
| 44 | Number of Proper Nouns | Count of tokens predicted as `PROPN` by Stanza Arabic POS tagging |
| 66 | Number of Genitives | Count of eligible nominal tokens predicted with the morphological feature `Case=Gen` |
| 88 | Semantic Similarity Between Sentences | Mean pairwise cosine similarity of normalized sentence embeddings |

The four features are the complete individual assignment confirmed for roster position 22. The sentence encoder is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Mean sentence embeddings also provide an abstract-level representation for the neural network.

## Experimental results

The following results were obtained on the held-out test set of 5,491 texts. Precision, recall and F1 refer to the positive (AI-generated) class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BERT-derived embeddings + neural network** | **0.9689** | 0.9913 | 0.9746 | **0.9829** | **0.9894** |
| Linear SVM (combined) | 0.9667 | 0.9929 | 0.9707 | 0.9817 | 0.9889 |
| Random forest (combined) | 0.9572 | 0.9716 | 0.9822 | 0.9768 | 0.9794 |
| Logistic regression (combined) | 0.9466 | 0.9952 | 0.9465 | 0.9702 | 0.9877 |
| Logistic regression (TF-IDF) | 0.9443 | 0.9971 | 0.9421 | 0.9688 | 0.9884 |
| Logistic regression (stylometric) | 0.7028 | 0.9654 | 0.7016 | 0.8126 | 0.7971 |

The validation-selected neural network achieved 96.89% test accuracy. Linear SVM was the best traditional model. Adding the four stylometric features to TF-IDF increased logistic regression F1 from 0.9688 to 0.9702. Word-frequency entropy had the largest positive permutation importance among the four assigned features, while TF-IDF as a block contributed more than any individual assigned feature.

## Repository organization

```text
arabic-ai-text-detection/
├── MSIS822_Arabic_AI_Text_Detection.ipynb
├── reports/
│   ├── figures/
│   └── CSV experiment results
├── README.md
├── environment.yml
└── requirements.txt
```

- [Executed Jupyter notebook](MSIS822_Arabic_AI_Text_Detection.ipynb): complete workflow, code and experimental outputs.
- [Reports](reports/): evaluation metrics, hyperparameter search, feature importance and other experimental results.
- [Figures](reports/figures/): visualizations of the dataset, linguistic features, model performance and evaluation.
- [requirements.txt](requirements.txt) and [environment.yml](environment.yml): dependencies for reproducing the experiments.

Large reproducible artifacts, including datasets, embeddings and trained models, are not included in the repository. The notebook generates these artifacts when executed.

## Reproducing the experiments

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YassminAlthowaimer/arabic-ai-text-detection/blob/main/MSIS822_Arabic_AI_Text_Detection.ipynb)

1. Open the [notebook](MSIS822_Arabic_AI_Text_Detection.ipynb) in Google Colab or Jupyter Notebook.
2. Select a GPU runtime if available (recommended for Arabic grammatical tagging and sentence embedding extraction).
3. Run the notebook from top to bottom. The setup cell installs the required NLP packages; subsequent cells acquire the dataset, extract features, train models and save outputs.

For a local environment, clone the repository and install the dependencies:

```bash
git clone https://github.com/YassminAlthowaimer/arabic-ai-text-detection.git
cd arabic-ai-text-detection
pip install -r requirements.txt
```

Internet access is required to download the dataset and pretrained models. The notebook uses a fixed random seed of 42; small variations may occur across hardware and software environments. Generated files are written to `arabic_ai_detection/` relative to the working directory.

## Limitations and future work

- The dataset is strongly imbalanced, so accuracy and positive-class F1 should be interpreted alongside confusion matrices and class-specific metrics.
- Proper noun and genitive counts are automatic grammatical predictions rather than manually verified annotations. Errors in Arabic POS and morphological tagging may affect their reliability.
- Long sentences may be truncated by the sentence encoder, and single-sentence abstracts receive a semantic similarity value of zero by convention.
- The findings concern the included Arabic research abstracts and generation models; they do not establish performance on unseen models, other domains or individual texts outside the study.

Future work could validate grammatical annotations manually, study class imbalance further and evaluate cross-model and cross-domain generalization.

## References

- [KFUPM-JRCAI Arabic Generated Abstracts dataset](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)
- [Stanza](https://stanfordnlp.github.io/stanza/)
- [Multilingual MiniLM sentence encoder](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [Scikit-learn](https://scikit-learn.org/)
- [NLTK](https://www.nltk.org/)
- MSIS-822 Final Project Instructions.
