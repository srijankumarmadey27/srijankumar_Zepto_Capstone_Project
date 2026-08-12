import requests
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path
from urllib.parse import urljoin


BASE_URL = "https://books.toscrape.com/"
START_URL = BASE_URL + "index.html"
DATA_DIR = Path(__file__).resolve().parent / "data"


def get_soup(url):
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    response.encoding = "utf-8"

    return BeautifulSoup(response.text, "html.parser")


def get_category_links():
    soup = get_soup(START_URL)

    categories = {}

    for link in soup.select(".side_categories ul li ul li a"):
        category_name = link.get_text(strip=True)
        category_url = urljoin(BASE_URL, link.get("href"))
        categories[category_name] = category_url

    return categories


def scrape_category(category_name, category_url):
    books = []
    page_url = category_url

    while page_url:

        soup = get_soup(page_url)

        for article in soup.select("article.product_pod"):

            title = article.h3.a.get("title", "").strip()

            price = article.select_one(".price_color")
            price = price.get_text(strip=True) if price else ""

            rating_element = article.select_one(".star-rating")
            star_rating = ""

            if rating_element:
                classes = rating_element.get("class", [])
                if len(classes) >= 2:
                    star_rating = classes[1]

            availability = article.select_one(".availability")
            availability = (
                availability.get_text(" ", strip=True)
                if availability
                else ""
            )

            books.append({
                "title": title,
                "price": price,
                "star_rating": star_rating,
                "availability": availability,
                "category": category_name
            })

        next_button = soup.select_one("li.next a")

        if next_button:
            page_url = urljoin(page_url, next_button.get("href"))
        else:
            page_url = None

    return books


def main():

    categories = get_category_links()

    # Select at least 3 categories
    selected_categories = list(categories.items())[:3]

    all_books = []

    for category_name, category_url in selected_categories:

        print(f"Scraping category: {category_name}")

        books = scrape_category(
            category_name,
            category_url
        )

        all_books.extend(books)

        print(f"Books collected: {len(books)}")

    df = pd.DataFrame(all_books)

    print("\nTotal scraped books:", len(df))
    print("Categories:", df["category"].nunique())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_file = DATA_DIR / "books_raw.csv"
    df.to_csv(output_file, index=False)

    print(f"\nRaw data saved to {output_file}")


if __name__ == "__main__":
    main()

