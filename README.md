# Zepto Capstone Project

This repository contains the three modules required for the Zepto data and AI capstone project.

## Modules

### Module 1 — Data Pipeline

The Data Pipeline module demonstrates a complete raw-to-relational data engineering workflow.

The pipeline:

1. Scrapes product information from Books to Scrape.
2. Saves the raw scraped data.
3. Cleans and validates the data.
4. Converts prices using the required fixed currency conversion.
5. Loads normalized data into SQLite.
6. Executes SQL queries against the database.
7. Uses pandas for analytical queries.

Directory:

`/data_pipeline`

---

### Module 2 — Analytics Pipeline

The Analytics Pipeline uses the classic Titanic dataset loaded through Seaborn.

The pipeline:

1. Loads the Titanic dataset using `sns.load_dataset("titanic")`.
2. Profiles the dataset.
3. Identifies missing values and data-quality issues.
4. Cleans and preprocesses the data.
5. Performs exploratory data analysis.
6. Creates visualizations.
7. Builds a predictive machine-learning pipeline.
8. Evaluates the model using appropriate metrics.

Directory:

`/analytics`

---

### Module 3 — Support Assistant

The Support Assistant is a small GenAI/RAG service for Zepto support-policy questions.

The pipeline:

1. Loads eight Zepto policy documents.
2. Chunks the documents.
3. Generates local embeddings using `all-MiniLM-L6-v2`.
4. Stores vectors in ChromaDB.
5. Uses LangGraph for intent routing.
6. Retrieves the top three relevant policy chunks.
7. Generates a grounded answer.
8. Validates the response using Pydantic.
9. Exposes the service through FastAPI.
10. Provides a Dockerfile for local container execution.

The graded baseline uses deterministic offline mock LLM behavior.

---

## Project Architecture

```text
                         ZEPTO CAPSTONE PROJECT
                                  |
             +--------------------+--------------------+
             |                    |                    |
             v                    v                    v
       DATA PIPELINE          ANALYTICS          SUPPORT ASSISTANT
             |                    |                    |
             v                    v                    v
      Web Scraping          Data Profiling       Policy Documents
             |                    |                    |
             v                    v                    v
       Data Cleaning         EDA + Charts        Embeddings
             |                    |                    |
             v                    v                    v
      SQLite Database        ML Pipeline          ChromaDB
             |                    |                    |
             v                    v                    v
       SQL + Pandas          Evaluation          LangGraph
                                                       |
                                                       v
                                                    FastAPI
                                                       |
                                                       v
                                                     Docker
```

## Installation

Create and activate a Python virtual environment.

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Module-Specific Installation

Each module also contains its own `requirements.txt`.

### Module 1

```powershell
cd data_pipeline
pip install -r requirements.txt
```

### Module 2

```powershell
cd analytics
pip install -r requirements.txt
```

### Module 3

```powershell
cd support_assistant
pip install -r requirements.txt
```

## Running the Project

Each module has its own README containing detailed execution instructions.

## Technologies

### Module 1

* Python
* Requests
* BeautifulSoup
* pandas
* SQLite
* SQL

### Module 2

* Python
* pandas
* NumPy
* Seaborn
* Matplotlib
* scikit-learn

### Module 3

* Python
* LangGraph
* ChromaDB
* Sentence Transformers
* Pydantic
* FastAPI
* Uvicorn
* Docker

## Offline Requirement

The Support Assistant is designed to run in deterministic mock mode.

`MOCK_LLM` is left unset by default.

Therefore no LLM API key is required for the graded implementation.

## Repository Structure

```text
zepto_capstone_project/
│
├── README.md
├── requirements.txt
│
├── data_pipeline/
│   ├── README.md
│   ├── requirements.txt
│   ├── scrape_books.py
│   ├── clean_data.py
│   ├── load_database.py
│   ├── query_database.py
│   └── data/
│
├── analytics/
│   ├── README.md
│   ├── requirements.txt
│   ├── main.py
│   └── outputs/
│
└── support_assistant/
    ├── README.md
    ├── requirements.txt
    ├── main.py
    ├── Dockerfile
    └── docs/
```

## Conclusion

The project demonstrates three connected capabilities:

* Data engineering
* Data analytics and machine learning
* Retrieval-augmented GenAI application development
