import sqlite3
import pandas as pd


DATABASE = "database/books.db"


def run_query(connection, query, query_number):

    print("\n" + "=" * 70)
    print(f"QUERY {query_number}")
    print("=" * 70)

    print(query)

    result = pd.read_sql_query(
        query,
        connection
    )

    print("\nOUTPUT:")
    print(result.to_string(index=False))

    result.to_csv(
        f"outputs/query{query_number}.csv",
        index=False
    )

    return result


def main():

    connection = sqlite3.connect(DATABASE)

    # -----------------------------------------
    # Query 1
    # SELECT + WHERE
    # -----------------------------------------

    query1 = """
        SELECT title, price_gbp, rating
        FROM books
        WHERE rating >= 4
    """

    result1 = run_query(
        connection,
        query1,
        1
    )

    # -----------------------------------------
    # Query 2
    # ORDER BY + LIMIT
    # -----------------------------------------

    query2 = """
        SELECT title, price_gbp, rating
        FROM books
        ORDER BY price_gbp DESC
        LIMIT 10
    """

    result2 = run_query(
        connection,
        query2,
        2
    )

    # -----------------------------------------
    # Query 3
    # DISTINCT
    # -----------------------------------------

    query3 = """
        SELECT DISTINCT category_name AS category
        FROM categories
        ORDER BY category_name
    """

    result3 = run_query(
        connection,
        query3,
        3
    )

    # -----------------------------------------
    # Query 4
    # BETWEEN
    # -----------------------------------------

    query4 = """
        SELECT title, price_gbp, price_inr
        FROM books
        WHERE price_gbp BETWEEN 20 AND 40
        ORDER BY price_gbp
    """

    result4 = run_query(
        connection,
        query4,
        4
    )

    # -----------------------------------------
    # Query 5
    # IN
    # -----------------------------------------

    query5 = """
        SELECT b.title,
               c.category_name AS category
        FROM books b
        JOIN categories c
            ON b.category_id = c.category_id
        ORDER BY c.category_name, b.title
        LIMIT 20
    """

    result5 = run_query(
        connection,
        query5,
        5
    )

    # -----------------------------------------
    # Query 6
    # JOIN
    # -----------------------------------------

    join_query = """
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

    join_result = run_query(
        connection,
        join_query,
        6
    )

    connection.close()

    # Save all output
    with open(
        "outputs/query_outputs.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("QUERY 1\n")
        file.write(query1)
        file.write("\n\n")

        file.write("QUERY 2\n")
        file.write(query2)
        file.write("\n\n")

        file.write("QUERY 3\n")
        file.write(query3)
        file.write("\n\n")

        file.write("QUERY 4\n")
        file.write(query4)
        file.write("\n\n")

        file.write("QUERY 5\n")
        file.write(query5)
        file.write("\n\n")

        file.write("QUERY 6 - JOIN\n")
        file.write(join_query)
        file.write("\n\n")


if __name__ == "__main__":
    main()