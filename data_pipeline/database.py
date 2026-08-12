import sqlite3
import pandas as pd


DATABASE = "database/books.db"


def create_database():

    df = pd.read_csv("data/books_cleaned.csv")

    connection = sqlite3.connect(DATABASE)

    cursor = connection.cursor()

    # Enable foreign-key enforcement
    cursor.execute("PRAGMA foreign_keys = ON")

    # Drop existing tables
    cursor.execute("DROP TABLE IF EXISTS books")
    cursor.execute("DROP TABLE IF EXISTS categories")

    # -----------------------------------------
    # Categories table
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT NOT NULL UNIQUE
        )
    """)

    # -----------------------------------------
    # Books table
    # -----------------------------------------

    cursor.execute("""
        CREATE TABLE books (
            book_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            price_gbp REAL NOT NULL,
            price_inr REAL NOT NULL,
            rating INTEGER NOT NULL,
            in_stock INTEGER NOT NULL,
            category_id INTEGER NOT NULL,
            FOREIGN KEY (category_id)
                REFERENCES categories(category_id)
        )
    """)

    # -----------------------------------------
    # Insert categories
    # -----------------------------------------

    categories = df["category"].drop_duplicates()

    for category in categories:

        cursor.execute(
            """
            INSERT INTO categories (category_name)
            VALUES (?)
            """,
            (category,)
        )

    # -----------------------------------------
    # Insert books
    # -----------------------------------------

    for _, row in df.iterrows():

        cursor.execute(
            """
            SELECT category_id
            FROM categories
            WHERE category_name = ?
            """,
            (row["category"],)
        )

        category_id = cursor.fetchone()[0]

        cursor.execute(
            """
            INSERT INTO books
            (
                title,
                price_gbp,
                price_inr,
                rating,
                in_stock,
                category_id
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["title"],
                row["price_gbp"],
                row["price_inr"],
                row["rating"],
                int(row["in_stock"]),
                category_id
            )
        )

    connection.commit()

    print("Database created successfully.")

    print(
        "Books inserted:",
        cursor.execute(
            "SELECT COUNT(*) FROM books"
        ).fetchone()[0]
    )

    print(
        "Categories inserted:",
        cursor.execute(
            "SELECT COUNT(*) FROM categories"
        ).fetchone()[0]
    )

    connection.close()


if __name__ == "__main__":
    create_database()