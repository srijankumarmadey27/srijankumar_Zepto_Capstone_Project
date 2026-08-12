import pandas as pd


GBP_TO_INR = 105.50


RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}


def clean_data():

    df = pd.read_csv("data/books_raw.csv")

    print("Raw rows:", len(df))

    # -----------------------------------------
    # Price
    # -----------------------------------------

    df["price_gbp"] = (
        df["price"]
        .astype(str)
        .str.replace(r"[^0-9\.\-]", "", regex=True)
        .str.strip()
    )

    df["price_gbp"] = pd.to_numeric(
        df["price_gbp"],
        errors="coerce"
    )

    # Median imputation for invalid numeric prices
    price_median = df["price_gbp"].median()

    df["price_gbp"] = df["price_gbp"].fillna(
        price_median
    )

    # -----------------------------------------
    # Rating
    # -----------------------------------------

    df["rating"] = df["star_rating"].map(RATING_MAP)

    # Median imputation for invalid rating
    rating_median = int(df["rating"].median())

    df["rating"] = df["rating"].fillna(
        rating_median
    ).astype(int)

    # -----------------------------------------
    # Availability
    # -----------------------------------------

    df["in_stock"] = (
        df["availability"]
        .astype(str)
        .str.contains(
            "In stock",
            case=False,
            na=False
        )
    )

    # -----------------------------------------
    # Fixed currency conversion
    # -----------------------------------------

    df["price_inr"] = (
        df["price_gbp"] * GBP_TO_INR
    ).round(2)

    # -----------------------------------------
    # Select final columns
    # -----------------------------------------

    df = df[
        [
            "title",
            "price_gbp",
            "price_inr",
            "rating",
            "in_stock",
            "category"
        ]
    ]

    print("\nCleaned data:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nNumber of rows:", len(df))
    print("Number of categories:", df["category"].nunique())

    df.to_csv(
        "data/books_cleaned.csv",
        index=False
    )

    print("\nCleaned data saved to:")
    print("data/books_cleaned.csv")

    return df


if __name__ == "__main__":
    clean_data()