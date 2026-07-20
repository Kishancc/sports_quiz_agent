"""
Live web search via DuckDuckGo. Keeps quiz content fresh by pulling in
recent tournament/match news that a static vector database wouldn't know
about.
"""

from datetime import datetime
from src.config import WEB_SEARCH_MAX_RESULTS

try:
    from ddgs import DDGS  # current package name (duckduckgo-search was renamed to ddgs)
except ImportError:
    try:
        from duckduckgo_search import DDGS  # fallback for older installs
    except ImportError:
        DDGS = None


def get_live_news_context(sport_name: str, max_results: int = WEB_SEARCH_MAX_RESULTS) -> str:
    """
    Searches the live web for recent sport news, matches, or events and
    returns a unified text block of the top snippets. Fails soft: if the
    search errors out (network, rate limit, missing dependency) we return a
    clear placeholder instead of crashing the whole pipeline, since the
    ChromaDB facts alone are enough to generate a valid quiz.
    """
    if DDGS is None:
        return "Live web search unavailable (duckduckgo-search not installed)."

    current_year = datetime.now().year
    search_query = f"{sport_name} latest tournament results championship winners news {current_year}"
    retrieved_texts = []

    try:
        with DDGS() as ddgs:
            results = ddgs.text(search_query, max_results=max_results)
            for index, r in enumerate(results, start=1):
                title = r.get("title", "No Title")
                snippet = r.get("body", "No Snippet Content Available")
                retrieved_texts.append(f"Web Source {index}: {title}\nSnippet: {snippet}")
    except Exception as e:
        print(f"[search] Web search failed: {e}")
        return "No recent search engine updates available due to system connectivity."

    if not retrieved_texts:
        return "No recent search engine updates were found for this sport."

    return "\n\n".join(retrieved_texts)
