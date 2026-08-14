Zepto Capstone Project
Data Engineering, Analytics, Machine Learning & Generative AI
1. Project Introduction

The Zepto Capstone Project is designed as an end-to-end Data and AI project. The main idea of the project is to show how data can be collected, cleaned, stored, analyzed, used for prediction, and finally connected to a practical Generative AI application.

The project is divided into three modules:

Data Pipeline – focuses on data engineering.
Analytics Pipeline – focuses on data analysis and machine learning.
Support Assistant – focuses on RAG and Generative AI.

Although the three modules are separate, together they demonstrate a complete modern data workflow.

2. Overall Project Architecture
                         ┌─────────────────────────────┐
                         │     ZEPTO CAPSTONE PROJECT  │
                         └──────────────┬──────────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
              ▼                         ▼                         ▼
   ┌───────────────────┐     ┌───────────────────┐     ┌───────────────────┐
   │  MODULE 1         │     │  MODULE 2         │     │  MODULE 3         │
   │  DATA PIPELINE    │     │  ANALYTICS        │     │  SUPPORT ASSISTANT│
   └─────────┬─────────┘     └─────────┬─────────┘     └─────────┬─────────┘
             │                         │                         │
             ▼                         ▼                         ▼
       Web Scraping             Titanic Dataset          Policy Documents
             │                         │                         │
             ▼                         ▼                         ▼
       Data Cleaning             Data Profiling          Document Chunking
             │                         │                         │
             ▼                         ▼                         ▼
      Currency Conversion          EDA & Charts             Embeddings
             │                         │                         │
             ▼                         ▼                         ▼
       SQLite Database          ML Pipeline               ChromaDB
             │                         │                         │
             ▼                         ▼                         ▼
        SQL + Pandas              Evaluation              LangGraph
                                                               │
                                                               ▼
                                                            FastAPI
                                                               │
                                                               ▼
                                                             Docker

The three modules therefore cover:

DATA
 │
 ├──► ENGINEERING
 │
 ├──► ANALYTICS
 │
 ├──► MACHINE LEARNING
 │
 └──► GENERATIVE AI
3. Module 1 — Data Pipeline
3.1 Objective

The purpose of Module 1 is to demonstrate how raw information from a website can be converted into clean, structured and queryable data.

The pipeline follows a typical data-engineering pattern:

Website
   │
   ▼
Scraping
   │
   ▼
Raw Data
   │
   ▼
Cleaning & Validation
   │
   ▼
Transformation
   │
   ▼
SQLite Database
   │
   ▼
SQL Queries
   │
   ▼
Pandas Analysis

The data source used is Books to Scrape, a website specifically created for scraping practice.

3.2 Web Scraping

The project uses:

Python
requests
BeautifulSoup

The scraper collects book information from multiple categories/pages.

The required final dataset contains at least:

60 books
3 or more categories

The main fields collected are:

Title
Price
Star Rating
Availability
Category
Scraping Flow
                 BOOKS TO SCRAPE
                       │
                       ▼
                  HTTP Request
                       │
                       ▼
                 HTML Response
                       │
                       ▼
                BeautifulSoup
                       │
              ┌────────┼────────┐
              ▼        ▼        ▼
            Title    Price    Rating
              │        │        │
              └────────┼────────┘
                       ▼
                  Availability
                       │
                       ▼
                    Category
                       │
                       ▼
                   Raw Dataset
4. Data Cleaning

Raw web data cannot always be used directly for analysis.

Therefore, the project performs several cleaning operations.

Price Cleaning

The website provides prices in GBP, for example:

£51.77

The currency symbol is removed and the value is converted to a floating-point number:

51.77

The cleaned column is:

price_gbp
Star Rating Cleaning

The website provides ratings as text.

The project converts:

One     → 1
Two     → 2
Three   → 3
Four    → 4
Five    → 5

The resulting column is:

rating

This makes the rating suitable for numerical analysis.

Availability Cleaning

Availability text is converted into a boolean field:

in_stock

This makes it easier to perform queries such as:

Show all books currently in stock.
5. Handling Invalid Data

A good data pipeline should not crash simply because one scraped value is unexpected.

The project therefore handles parsing problems defensibly.

For numeric fields:

Invalid numeric value
        │
        ▼
Median Imputation

For essential information such as title or category:

Missing essential field
        │
        ▼
Drop affected row

This keeps the final dataset usable while documenting the cleaning decision.

6. Fixed Currency Conversion

One important requirement of Module 1 is the fixed conversion rate:

1 GBP = 105.50 INR

The project does not use a live exchange-rate API for this required calculation.

The formula is:

price_inr = price_gbp × 105.50

For example:

Price = £20


20 × 105.50
     =
₹2,110

This makes the result deterministic and reproducible.

7. Database Design

After cleaning and transformation, the data is loaded into a normalized SQLite database.

The database contains at least two related tables.

┌───────────────────────────┐
│       categories          │
├───────────────────────────┤
│ category_id  PK           │
│ category_name UNIQUE      │
└─────────────┬─────────────┘
              │
              │ 1
              │
              │
              │ many
              ▼
┌───────────────────────────┐
│          books            │
├───────────────────────────┤
│ book_id       PK          │
│ title                     │
│ price_gbp                 │
│ price_inr                 │
│ rating                    │
│ in_stock                  │
│ category_id  FK           │
└───────────────────────────┘

The foreign key relationship prevents unnecessary repetition of category information.

8. SQL Analysis

The database is queried using SQL.

The project demonstrates:

SELECT
WHERE
ORDER BY
LIMIT
DISTINCT
IN / BETWEEN
JOIN

For example:

                    SQLite Database
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
          SELECT         WHERE         ORDER BY
             │             │             │
             └─────────────┼─────────────┘
                           ▼
                         LIMIT
                           │
                           ▼
                     DISTINCT / IN
                           │
                           ▼
                         JOIN
                           │
                           ▼
                    Analytical Output

The query strings and outputs are saved so the results can be inspected after execution.

9. SQL and Pandas Comparison

One of the important parts of the module is demonstrating that the same analytical result can be obtained using SQL and pandas.

SQL Approach
books + categories
        │
        ▼
      SQL JOIN
        │
        ▼
   DataFrame result
Pandas Approach
Books DataFrame
       +
Categories DataFrame
       │
       ▼
   pd.merge()
       │
       ▼
DataFrame result

The two results are compared to verify that they match.

This demonstrates both database-side and Python-side analytical skills.

10. Module 2 — Analytics Pipeline
Objective

Module 2 focuses on turning a dataset into useful analytical and predictive information.

The Titanic dataset is loaded using:

sns.load_dataset("titanic")

The complete workflow is:

                 TITANIC DATASET
                       │
                       ▼
                Data Profiling
                       │
                       ▼
              Missing Value Check
                       │
                       ▼
                  Data Cleaning
                       │
                       ▼
            Exploratory Data Analysis
                       │
                       ▼
                 Visualization
                       │
                       ▼
              Feature Preparation
                       │
                       ▼
                 Train/Test Split
                       │
                       ▼
              Machine Learning
                       │
                       ▼
                 Evaluation
                       │
                       ▼
                  Final Findings
11. Data Profiling

The first step is understanding the dataset.

The analysis examines:

Number of rows
Number of columns
Column names
Data types
Missing values
Duplicate records
Numerical columns
Categorical columns
Target distribution

This is important because modelling should not begin before understanding the data.

12. Data Quality Analysis

The dataset is checked for missing values and other quality problems.

The process can be represented as:

             Raw Dataset
                  │
                  ▼
          ┌───────────────┐
          │ Data Quality  │
          │    Checks     │
          └───────┬───────┘
                  │
        ┌─────────┼─────────┐
        ▼         ▼         ▼
     Missing   Duplicates  Types
       Data
        │
        ▼
   Cleaning Strategy
        │
        ▼
  Clean Dataset

The cleaning strategy is selected based on the type of variable and the nature of the missing information.

13. Exploratory Data Analysis

The EDA stage is used to understand the relationships in the Titanic dataset.

Important questions include:

How many passengers survived?
Was survival different between male and female passengers?
How did passenger class affect survival?
What patterns exist in passenger age?
How is fare related to passenger characteristics?

The analysis uses pandas, NumPy, Seaborn and Matplotlib.

14. Visualization

Visualizations help communicate the findings more clearly than raw numbers alone.

Typical analysis includes:

Survival Distribution
        │
        ├──► Survival by Gender
        │
        ├──► Survival by Passenger Class
        │
        ├──► Age Distribution
        │
        └──► Fare / Survival Patterns

Charts are saved as outputs where required.

15. Machine Learning

The project builds a predictive machine-learning pipeline to predict passenger survival.

The workflow is:

                 Features
                    │
                    ▼
             Train/Test Split
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       Training             Testing
          │                   │
          ▼                   │
    Preprocessing             │
          │                   │
          ▼                   │
      Model Training          │
          │                   │
          └─────────┬─────────┘
                    ▼
                 Prediction
                    │
                    ▼
                Evaluation

Candidate classification algorithms can include:

Logistic Regression
Decision Tree
Random Forest

The final implementation evaluates the selected models and identifies the stronger approach based on the project metrics.

16. Model Evaluation

The model is evaluated using classification metrics.

The main metrics include:

Accuracy
Precision
Recall
F1-score
Confusion Matrix

The purpose is not simply to achieve a high accuracy value, but to understand how the model performs across different aspects of classification.

17. Module 3 — Support Assistant
Objective

The third module is a practical Generative AI application.

It implements a document-grounded support assistant for Zepto policy questions.

The assistant uses a Retrieval-Augmented Generation (RAG) architecture.

18. RAG Architecture
                     USER QUESTION
                           │
                           ▼
                   Intent / Routing
                           │
                           ▼
                    Query Processing
                           │
                           ▼
                   Vector Similarity
                         Search
                           │
                           ▼
                  Top 3 Policy Chunks
                           │
                           ▼
                  Grounded Generation
                           │
                           ▼
                 Pydantic Validation
                           │
                           ▼
                     API Response

The major benefit of this architecture is that the answer can be grounded in the supplied policy documents.

19. Document Processing

The support documents go through several stages:

Policy Documents
       │
       ▼
Document Loading
       │
       ▼
Document Chunking
       │
       ▼
Embedding Generation
       │
       ▼
Vector Database

The project uses the local embedding model:

all-MiniLM-L6-v2
20. ChromaDB

ChromaDB is used as the vector store.

The basic retrieval process is:

User Question
      │
      ▼
Question Embedding
      │
      ▼
ChromaDB Search
      │
      ▼
Similarity Matching
      │
      ▼
Top 3 Relevant Chunks
      │
      ▼
Answer Generation

This allows the assistant to retrieve the most relevant sections of the support documentation.

21. LangGraph Workflow

LangGraph is used to organize the processing flow.

                 ┌─────────────────┐
                 │  User Question  │
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │ Intent Routing │
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │    Retrieval    │
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │ Answer Generate │
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │    Validation   │
                 └────────┬────────┘
                          ▼
                 ┌─────────────────┐
                 │     Response    │
                 └─────────────────┘

This makes the application workflow explicit and easier to test.

22. Structured Output

The response is validated using Pydantic.

This provides a consistent structure for the API response.

Generated Response
       │
       ▼
 Pydantic Validation
       │
   ┌───┴───┐
   ▼       ▼
Valid    Invalid
   │       │
   ▼       ▼
Return   Handle/
Response Reprocess

Structured output is particularly useful when the service is consumed by another application.

23. FastAPI

FastAPI provides the web/API layer for the Support Assistant.

The application can be started locally using the appropriate Uvicorn command.

Example:

cd support_assistant
uvicorn main:app --reload

The API makes the RAG functionality accessible through an HTTP interface.

24. Offline Mock Mode

The graded baseline is designed around deterministic offline mock LLM behaviour.

This is useful because the project can be tested without depending on:

Paid API services
API keys
External LLM availability
Variable external model responses

The goal is to make automated grading reproducible.

25. Docker

The Support Assistant includes Docker support.

The basic deployment flow is:

Python Application
       │
       ▼
   Dockerfile
       │
       ▼
 Docker Image
       │
       ▼
 Docker Container
       │
       ▼
   FastAPI Service

Example commands:

docker build -t zepto-support-assistant .

Then:

docker run -p 8000:8000 zepto-support-assistant
26. Complete Technology Stack
┌─────────────────────────────────────────────────────────┐
│                  ZEPTO TECHNOLOGY STACK                  │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  DATA ENGINEERING                                       │
│  Python | Requests | BeautifulSoup | SQLite | SQL       │
│                                                         │
│  DATA ANALYTICS                                         │
│  pandas | NumPy | Seaborn | Matplotlib                  │
│                                                         │
│  MACHINE LEARNING                                       │
│  scikit-learn                                            │
│                                                         │
│  GENERATIVE AI / RAG                                    │
│  LangGraph | ChromaDB | Sentence Transformers            │
│                                                         │
│  API                                                     │
│  FastAPI | Uvicorn                                      │
│                                                         │
│  DEPLOYMENT                                              │
│  Docker                                                  │
│                                                         │
└─────────────────────────────────────────────────────────┘
27. Project Folder Structure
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
│   ├── run_pipeline.py
│   ├── data/
│   ├── sql_queries/
│   └── outputs/
│
├── analytics/
│   ├── README.md
│   ├── requirements.txt
│   ├── main.py
│   ├── analytics.py
│   ├── outputs/
│   └── plots/
│
└── support_assistant/
    ├── README.md
    ├── requirements.txt
    ├── main.py
    ├── Dockerfile
    ├── docs/
    ├── tests/
    └── app/

The exact filenames should match the actual files submitted in the repository.

28. End-to-End Project View

The complete project can be understood as three stages:

                  ┌──────────────────┐
                  │   RAW INFORMATION│
                  └─────────┬────────┘
                            │
          ┌─────────────────┼──────────────────┐
          │                 │                  │
          ▼                 ▼                  ▼
     Web Catalog        Titanic Data       Policy Docs
          │                 │                  │
          ▼                 ▼                  ▼
       CLEANING          ANALYSIS          CHUNKING
          │                 │                  │
          ▼                 ▼                  ▼
       DATABASE              ML             EMBEDDINGS
          │                 │                  │
          ▼                 ▼                  ▼
        SQL              PREDICTION         CHROMADB
          │                 │                  │
          └─────────────────┼──────────────────┘
                            ▼
                    DATA & AI SOLUTION
                            │
                            ▼
                    PRACTICAL OUTPUTS
29. What I Learned From This Project

This project provides practical experience beyond simply writing Python code.

Data Engineering

I learned how raw website information can be collected, cleaned, transformed and stored in a relational database.

SQL

I learned how normalized tables can be queried using different SQL operations and how SQL results can be connected with pandas.

Data Analytics

I learned the importance of understanding a dataset before applying machine learning.

Machine Learning

I learned how preprocessing, train/test splitting and evaluation are important for building a reliable predictive model.

Generative AI

I learned how a RAG system can use a document collection and vector search to provide more grounded answers.

API Development

I learned how a machine-learning/GenAI workflow can be exposed through a FastAPI service.

Deployment

I also gained experience with Docker and reproducible project execution.

30. Final Conclusion
Conclusion

Working on this Zepto Capstone Project helped me understand how different parts of a real-world Data and AI project fit together.

In the first module, I started with raw information from a website and built a complete data pipeline. I learned that collecting data is only the first step. The data has to be cleaned properly, converted into useful formats, stored in a well-designed database and then validated through SQL and pandas.

The second module helped me move from data engineering to data analysis. By working with the Titanic dataset, I understood the importance of profiling the data before modelling, handling missing values carefully, visualizing patterns and evaluating machine-learning models using more than just accuracy.

The third module introduced me to a different side of AI. Instead of expecting a language model to know everything, the Support Assistant retrieves relevant information from a collection of Zepto policy documents and uses that information to produce a grounded response. Using embeddings, ChromaDB, LangGraph, Pydantic and FastAPI helped me understand how a RAG-based application can be organized as a complete service.

Overall, this project gave me a better understanding of the complete journey:

        RAW DATA
           │
           ▼
    DATA ENGINEERING
           │
           ▼
      DATA ANALYSIS
           │
           ▼
   MACHINE LEARNING
           │
           ▼
    KNOWLEDGE RETRIEVAL
           │
           ▼
      GENERATIVE AI
           │
           ▼
      API / SERVICE
           │
           ▼
   PRACTICAL AI SOLUTION

The biggest learning from the project is that a successful AI solution is not only about the model. Good data preparation, reliable processing, proper evaluation, clear architecture and reproducible execution are equally important.

This capstone brings all these areas together in one project and provides practical experience in building a solution from the initial data stage all the way to an AI-powered application.