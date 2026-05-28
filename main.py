from transformers import pipeline
import feedparser

# RSS-flöde från MIT AI News
rss_url = "https://news.mit.edu/rss/topic/artificial-intelligence2"

# Hämtar RSS-data
feed = feedparser.parse(rss_url)

# AI-modell för sentiment/textanalys
classifier = pipeline("text-classification")

print("\nSenaste AI-artiklar:\n")

# Loopar igenom artiklar
for entry in feed.entries[:3]:

    print("Titel:", entry.title)
    print("Länk:", entry.link)

    article_text = entry.summary

    # AI-analys
    result = classifier(article_text[:200])

    print("\nAI-analys:")
    print(result)

    print("\n" + "-" * 50 + "\n")