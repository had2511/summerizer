import requests

def fetch_news(api_key, country='us'):
    url = f"https://newsapi.org/v2/top-headlines?country={country}&apiKey={api_key}"
    response = requests.get(url)
    print("🔎 API Response:", response.json())

    articles = response.json().get('articles', [])
    return [article['title'] + ". " + article['description'] for article in articles if article['description']]
