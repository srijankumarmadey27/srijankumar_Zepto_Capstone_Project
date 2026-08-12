import sqlite3
import pandas as pd


DATABASE = "database/books.db"


def main():

    connection = sqlite3.connect(DATABASE)

    # =========================================
    # SQL JOIN using pd.read_sql
    # =========================================

    sql_join = """
        SELECT
            c.category_name,
            b.title,
            b.price_gbp,
            b.price_inr,
            b.rating,
            b.in_stock
        FROM books b
        JOIN categories c
            ON b.category_id = c.category_id
        ORDER BY
            c.category_name,
            b.rating DESC,
            b.title
        LIMIT 10
    """

    sql_result = pd.read_sql(
        sql_join,
        connection
    )

    print("\nRESULT USING pd.read_sql():")
    print(sql_result)

    # =========================================
    # Read original tables into pandas
    # =========================================

    books_df = pd.read_sql(
        """
        SELECT
            book_id,
            title,
            price_gbp,
            price_inr,
            rating,
            in_stock,
            category_id
        FROM books
        """,
        connection
    )

    categories_df = pd.read_sql(
        """
        SELECT
            category_id,
            category_name
        FROM categories
        """,
        connection
    )

    # =========================================
    # Reproduce JOIN using pd.merge
    # =========================================

    merge_result = pd.merge(
        books_df,
        categories_df,
        on="category_id",
        how="inner"
    )

    merge_result = merge_result[
        [
            "category_name",
            "title",
            "price_gbp",
            "price_inr",
            "rating",
            "in_stock"
        ]
    ]

    merge_result = merge_result.sort_values(
        [
            "category_name",
            "rating",
            "title"
        ],
        ascending=[
            True,
            False,
            True
        ]
    ).head(10)

    merge_result = merge_result.reset_index(
        drop=True
    )

    print("\nRESULT USING pd.merge():")
    print(merge_result)

    # =========================================
    # Compare
    # =========================================

    sql_compare = sql_result.reset_index(
        drop=True
    )

    equivalent = sql_compare.equals(
        merge_result
    )

    print("\nAre both results equivalent?")
    print(equivalent)

    # Save comparison
    comparison = pd.concat(
        [
            sql_compare.add_prefix("sql_"),
            merge_result.add_prefix("merge_")
        ],
        axis=1
    )

    comparison.to_csv(
        "outputs/join_comparison.csv",
        index=False
    )

    connection.close()


if __name__ == "__main__":
    main()