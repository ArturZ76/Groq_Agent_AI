from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_core.tools import tool
from datetime import datetime
from duckduckgo_search import DDGS

@tool
def search_tool(query: str) -> str:
    """Search the web for information using DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = [r for r in ddgs.text(query, max_results=5)]
            return str(results) if results else "No results found."
    except Exception as e:
        return f"Error during search: {e}"

@tool  
def save_to_txt(data: str, filename: str = "research_output.txt"):
    """Saves research data to a text file. Use this at the end of the process."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formated_text = f"\n--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formated_text)

    return f"Data successfully saved to {filename}"

    
api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=2)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

