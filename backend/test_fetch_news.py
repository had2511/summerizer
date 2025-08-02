from news_fetcher import fetch_news

API_KEY = "3fdc3cb3e0ac438cbefbf284aba2f81c"

articles = fetch_news(API_KEY)  # no category now

print(f"🧾 Total articles fetched: {len(articles)}")
for i, article in enumerate(articles[:5], start=1):
    print(f"\n📰 Article {i}:\n{article}")
