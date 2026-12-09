# NLP Document Q&A Workbench & Applied Machine Learning Suite

An end-to-end **Document Question Answering (Q&A) Chatbot** built with **Python** and **Streamlit**, accompanied by a comprehensive collection of **Natural Language Processing (NLP)**, **Data Preprocessing**, **Exploratory Data Analysis (EDA)**, and **Supervised Machine Learning** implementations.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Highlights & Capabilities](#key-highlights--capabilities)
3. [Tech Stack](#tech-stack)
4. [Complete Repository Breakdown](#complete-repository-breakdown)
   - [A. Document Q&A & Streamlit Application](#a-document-qa--streamlit-application)
   - [B. Natural Language Processing (NLP) & Sentiment Analysis](#b-natural-language-processing-nlp--sentiment-analysis)
   - [C. Data Preprocessing & Data Science Foundations](#c-data-preprocessing--data-science-foundations)
   - [D. Supervised Machine Learning Models](#d-supervised-machine-learning-models)
   - [E. Reference Documents & Benchmark Datasets](#e-reference-documents--benchmark-datasets)
5. [Architecture & Workflow](#architecture--workflow)
6. [Installation & Local Setup](#installation--local-setup)
7. [How to Run](#how-to-run)
8. [Future Roadmap](#future-roadmap)
9. [Author](#author)

---

## Project Overview
This repository serves as a unified workspace combining an interactive **AI Document Q&A System** with practical **Machine Learning and NLP pipelines**. 

The core application enables users to query unstructured text and research documents (such as the classic Transformer paper *Attention Is All You Need* — `1706.03762v7.pdf` and custom text corpora `cppData.txt`) through a clean Streamlit web interface. Alongside the chatbot, the repository houses modular Python scripts and Jupyter Notebooks demonstrating core data engineering, statistical modeling, regression analysis, classification, and text analytics workflows.

---

## Key Highlights & Capabilities
- **Interactive Streamlit Web Interface:** User-friendly frontend (`app.py`, `streamlitControllls.py`) for querying documents and interacting with model outputs in real time.
- **Document & Text Q&A Pipelines:** Dedicated notebooks and scripts (`cppQ&A.ipynb`, `cppApp.py`) for parsing text sources, retrieving context, and answering user queries.
- **NLP & Sentiment Modeling:** End-to-end text processing, tokenization/vectorization, and sentiment classification (`nlpm.ipynb`, `sentimentAnalysis.ipynb`, `sentimentanalysis.py`).
- **Complete ML Lifecycle Coverage:** Hands-on implementations of data cleaning, feature scaling, visualization, linear/multiple/polynomial regression, and K-Nearest Neighbors (KNN).
- **Multi-Domain Datasets Included:** Pre-loaded with 9 structured `.csv` datasets across finance, retail, manufacturing, HR, and marketing domains for reproducible experiments.

---

## Tech Stack
- **Programming Language:** Python 3.x
- **Web Framework / UI:** Streamlit
- **Data Manipulation & Numerics:** NumPy, Pandas
- **Data Visualization:** Matplotlib
- **Machine Learning & NLP:** Scikit-Learn, NLTK / NLP toolkits
- **Development Environment:** Jupyter Notebook, VS Code

---

## Complete Repository Breakdown

### A. Document Q&A & Streamlit Application
| File Name | Type | Description |
| :--- | :--- | :--- |
| `app.py` | Python Script | Primary entry point for the Streamlit Document Q&A web application. |
| `streamlitControllls.py` | Python Script | UI widgets, layout controls, and interactive components for the Streamlit frontend. |
| `cppApp.py` | Python Script | Backend/application logic for domain-specific C++ / text Q&A execution. |
| `cppQ&A.ipynb` | Jupyter Notebook | Interactive notebook prototyping the document Q&A pipeline, prompt/query testing, and response evaluation. |
| `requirements.txt` | Text Config | List of Python packages and dependencies required to run the applications and notebooks. |

---

### B. Natural Language Processing (NLP) & Sentiment Analysis
| File Name | Type | Description |
| :--- | :--- | :--- |
| `nlpm.ipynb` | Jupyter Notebook | Core NLP workflow covering text cleaning, tokenization, feature extraction, and language modeling experiments. |
| `sentimentAnalysis.ipynb` | Jupyter Notebook | Step-by-step sentiment analysis pipeline including preprocessing, vectorization, and model evaluation. |
| `sentimentanalysis.py` | Python Script | Standalone Python script for running sentiment classification on text inputs. |

---

### C. Data Preprocessing & Data Science Foundations
| File Name | Type | Description |
| :--- | :--- | :--- |
| `dataPreprocessing.ipynb` | Jupyter Notebook | Data cleaning pipeline handling missing values, categorical encoding, train-test splitting, and feature scaling. |
| `numpyPractice.ipynb` | Jupyter Notebook | Numerical computing exercises covering multi-dimensional arrays, broadcasting, and matrix operations. |
| `pandasM.ipynb` | Jupyter Notebook | Data wrangling, filtering, grouping, merging, and summary statistics using Pandas DataFrames. |
| `matplotlibM.ipynb` | Jupyter Notebook | Data visualization workflows using line plots, bar charts, scatter plots, and distributions. |
| `miniproject1.ipynb` | Jupyter Notebook | Applied mini-project combining data exploration, preprocessing, and predictive modeling. |

---

### D. Supervised Machine Learning Models
| File Name | Type | Description |
| :--- | :--- | :--- |
| `simplelinearregression.ipynb` | Jupyter Notebook | Simple Linear Regression modeling single-variable continuous relationships. |
| `linearRegression.py` | Python Script | Standalone script implementation of Linear Regression with model training and prediction. |
| `multiplelinearregression.ipynb` | Jupyter Notebook | Multiple Linear Regression analyzing multi-feature impacts (e.g., startup profit prediction). |
| `polynomiallinearregression.ipynb` | Jupyter Notebook | Non-linear curve fitting using Polynomial Linear Regression. |
| `polynomialRegression.py` | Python Script | Script-based implementation of Polynomial Regression features and model fitting. |
| `polypractice.ipynb` | Jupyter Notebook | Additional experimentation comparing polynomial degrees and overfitting/underfitting trade-offs. |
| `k_nearest_neighbors.ipynb` | Jupyter Notebook | Supervised classification using the K-Nearest Neighbors (KNN) algorithm and decision boundary evaluation. |

---

### E. Reference Documents & Benchmark Datasets
| File Name | Format | Domain / Purpose |
| :--- | :--- | :--- |
| `1706.03762v7.pdf` | PDF Document | Research paper (*Attention Is All You Need*) used as a benchmark PDF for document Q&A testing. |
| `cppData.txt` | Text File | Raw text knowledge base used by `cppApp.py` and `cppQ&A.ipynb` for question answering. |
| `50_Startups.csv` | CSV Dataset | Financial & R&D spend data across 50 startups (used for Multiple Linear Regression). |
| `Churn_Modelling.csv` | CSV Dataset | Banking customer demographics and churn labels for classification tasks. |
| `Data.csv` | CSV Dataset | General tabular dataset used for data preprocessing (imputation, encoding, scaling). |
| `Mail_Customers.csv` | CSV Dataset | Customer profile and spending score data for customer segmentation/analysis. |
| `Position_Salaries.csv` | CSV Dataset | Organizational level vs. salary dataset used for Polynomial Regression. |
| `Salary_Data.csv` | CSV Dataset | Years of experience vs. salary dataset used for Simple Linear Regression. |
| `Social_Network_Ads.csv` | CSV Dataset | User age, estimated salary, and purchase behavior used for KNN classification. |
| `manufacturing.csv` | CSV Dataset | Industrial/manufacturing metrics used for regression and process modeling. |
| `test.csv` | CSV Dataset | Held-out test dataset for validating model predictions. |

---

## Architecture & Workflow

```text
  [ Raw Documents (PDF / TXT) ]        [ Structured Datasets (CSV) ]
               │                                     │
               ▼                                     ▼
  ┌─────────────────────────┐          ┌───────────────────────────┐
  │ Text Extraction & NLP   │          │ Data Cleaning & Scaling   │
  │ (nlpm, cppQ&A,          │          │ (dataPreprocessing,       │
  │  sentimentAnalysis)     │          │  pandasM, numpyPractice)  │
  └────────────┬────────────┘          └─────────────┬─────────────┘
               │                                     │
               ▼                                     ▼
  ┌─────────────────────────┐          ┌───────────────────────────┐
  │ Streamlit Q&A Interface │          │ ML Training & Evaluation  │
  │ (app.py,                │          │ (Regression, KNN,         │
  │  streamlitControllls.py)│          │  matplotlibM)             │
  └─────────────────────────┘          └───────────────────────────┘
