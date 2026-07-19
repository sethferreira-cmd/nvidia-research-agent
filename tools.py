from datetime import datetime

from langchain_core.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
import requests


def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data sucessfully saved to {filename}"


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file.",
)

search = DuckDuckGoSearchRun()
search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for information on a topic.",
)

def search_wikipedia(query: str) -> str:
    headers = {"User-Agent": "research-agent/1.0 (contact: example@example.com)"}
    resp = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
        },
        headers=headers,
        timeout=10,
    )
    results = resp.json().get("query", {}).get("search", [])
    if not results:
        return "No good Wikipedia Search Result was found"
    top = results[0]
    return f"{top['title']}: {top['snippet']}"


wiki_tool = Tool(
    name="wikipedia",
    func=search_wikipedia,
    description="Look up a topic on Wikipedia and get a short summary.",
)