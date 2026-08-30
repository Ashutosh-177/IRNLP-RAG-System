"""
Builds the knowledge-base corpus by pulling real Wikipedia articles via the
public MediaWiki Action API (no key required) and caching them as JSON.

Articles are grouped into topic clusters that were chosen because they contain
genuine cross-article relationships (a person appears in one article and is
the subject of another), which is what makes multi-hop questions over this
corpus real rather than contrived.

Usage: python data/fetch_corpus.py
"""

import json
import os
import time
import requests

API_URL = "https://en.wikipedia.org/w/api.php"
OUT_DIR = os.path.join(os.path.dirname(__file__), "corpus")
MAX_WORDS_PER_ARTICLE = 1500

# (title, cluster) — clusters give the topic groupings referenced by
# tests/test_queries.json when writing multi-hop questions.
ARTICLES = [
    # science / physics-chemistry Nobel laureates
    ("Marie Curie", "science"),
    ("Pierre Curie", "science"),
    ("Radioactivity", "science"),
    ("Nobel Prize in Physics", "science"),
    ("Nobel Prize in Chemistry", "science"),
    # programming languages
    ("Python (programming language)", "computing"),
    ("Guido van Rossum", "computing"),
    ("JavaScript", "computing"),
    ("Brendan Eich", "computing"),
    ("Netscape", "computing"),
    # mountaineering / geography
    ("Mount Everest", "mountaineering"),
    ("Tenzing Norgay", "mountaineering"),
    ("Edmund Hillary", "mountaineering"),
    ("K2", "mountaineering"),
    ("Nepal", "mountaineering"),
    # film
    ("Christopher Nolan", "film"),
    ("Inception", "film"),
    ("The Dark Knight", "film"),
    ("Heath Ledger", "film"),
    ("Batman Begins", "film"),
    # tech business
    ("Steve Jobs", "tech_business"),
    ("Apple Inc.", "tech_business"),
    ("Steve Wozniak", "tech_business"),
    ("NeXT", "tech_business"),
    ("Pixar", "tech_business"),
]


def fetch_extract(title: str) -> tuple[str, str]:
    """Returns (resolved_title, plaintext_extract) for a Wikipedia page."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "titles": title,
    }
    for attempt in range(5):
        resp = requests.get(API_URL, params=params, headers={"User-Agent": "nlp-rag-assignment/1.0"}, timeout=20)
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"  rate limited, waiting {wait}s ...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page:
        raise ValueError(f"Wikipedia page not found: {title}")
    return page["title"], page.get("extract", "")


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    articles = []
    for i, (title, cluster) in enumerate(ARTICLES):
        print(f"[{i+1}/{len(ARTICLES)}] fetching {title!r} ...")
        resolved_title, extract = fetch_extract(title)
        extract = truncate_words(extract, MAX_WORDS_PER_ARTICLE)
        doc_id = f"doc_{i:03d}"
        articles.append({
            "id": doc_id,
            "title": resolved_title,
            "cluster": cluster,
            "url": f"https://en.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}",
            "text": extract,
        })
        time.sleep(1.0)  # be polite to the API

    out_path = os.path.join(OUT_DIR, "articles.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)

    total_words = sum(len(a["text"].split()) for a in articles)
    print(f"\nSaved {len(articles)} articles ({total_words} words total) to {out_path}")


if __name__ == "__main__":
    main()
