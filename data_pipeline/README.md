Zepto Data Pipeline

Module 1 — Data Pipeline

This project implements a raw-to-relational data pipeline using
Books to Scrape.

Data Source

Website:

https://books.toscrape.com/

The website is a public scraping-practice website and requires no
login or API key.

Pipeline

The pipeline performs the following steps:

1. Scrape book information using requests and BeautifulSoup.
2. Collect data from at least three book categories.
3. Clean price, rating and availability fields.
4. Convert GBP prices to INR.
5. Store the cleaned data in SQLite.
6. Execute SQL queries.
7. Read SQL results using pandas.
8. Reproduce the JOIN using pandas.merge().
9. Compare both approaches.

Currency Conversion

The project-defined fixed baseline is:

1 GBP = 105.50 INR

This is an artificial fixed project constant and is not a live
currency exchange rate.

price_inr is calculated as:

price_inr = price_gbp * 105.50

No external currency API is used.

Cleaning Decisions

 Price

The pound currency symbol is removed and the value is converted
to float.

Invalid numeric values are converted to NaN and replaced with
the median price.

Rating

The textual ratings are converted as follows:

One = 1
Two = 2
Three = 3
Four = 4
Five = 5

Invalid numeric ratings are replaced with the median rating.

Availability

Rows containing "In stock" are converted to True.

Other availability values are converted to False.

Database

SQLite is used as the relational database.

categories

- category_id - Primary Key
- category_name - Unique category name

books

- book_id - Primary Key
- title
- price_gbp
- price_inr
- rating
- in_stock
- category_id - Foreign Key

The relationship is:

books.category_id -> categories.category_id

SQL Queries

The project contains queries demonstrating:

SELECT
WHERE
ORDER BY
LIMIT
DISTINCT
BETWEEN
IN
JOIN

Query strings and outputs are saved in:

outputs/query_outputs.txt

Individual query results are saved as CSV files.

Pandas Validation

SQL query results are loaded using:

pd.read_sql()

The JOIN is independently reproduced using:

pd.merge()

The two results are compared and confirmed to be equivalent.

Installation

Install dependencies:

pip install -r requirements.txt

 Run

Run the scraper:

python scrape_books.py

Run cleaning:

python pipeline.py

Create the SQLite database:

python database.py

Run SQL queries:

python queries.py

Run pandas JOIN comparison:

python merge_comparison.py