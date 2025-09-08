from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import os
import re

load_dotenv()

class AgentState(TypedDict):
    query: str
    research_results: str
    summary: str

# Initialize tools and LLM
search_tool = DuckDuckGoSearchRun()
news_api_key = os.getenv("NEWS_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.0)

def news_api_search(query: str, category: str = "") -> list:
    """Fetches articles with descriptions from NewsData API"""
    try:
        print(f"🔍 news_api_search called with: query='{query}', category='{category}'")
        
        # Build URL with optional category
        url = f"https://newsdata.io/api/1/latest?apikey={news_api_key}&q={query}"
        if category and category.lower() != "general":
            url += f"&category={category.lower()}"
        
        print(f"🌐 API URL: {url}")
        r = requests.get(url)
        data = r.json()
        print(f"📊 API Response status: {r.status_code}")
        print(f"📊 API Response keys: {list(data.keys()) if data else 'No data'}")
        
        if 'results' in data:
            print(f"📊 Number of results: {len(data['results'])}")
        else:
            print(f"📊 No 'results' key in response. Data: {data}")
            return []
        
        articles = []
        for article in data.get("results", [])[:10]:  # Get 10 articles
            articles.append({
                "title": article.get("title", ""),
                "description": article.get("description", ""),
                "link": article.get("link", ""),
                "source_id": article.get("source_id", "")
            })
        
        print(f"📊 Processed {len(articles)} articles")
        return articles
    except Exception as e:
        print(f"❌ Error fetching news: {str(e)}")
        return []

def scrape_url(urls: list[str]) -> list[dict]:
    """Scrapes article text from URLs"""
    main_data = []
    try:
        for url in urls:
            try:
                print(f"🔗 Scraping: {url}")
                r = requests.get(url, timeout=5)
                soup = BeautifulSoup(r.text, "html.parser")
                paragraphs = [p.get_text() for p in soup.find_all("p")]
                string_data = " ".join(paragraphs[:5])        
                print(f"✅ Successfully scraped: {url} (length: {len(string_data)})")
                data = {
                    "url": url,
                    "content": string_data,
                    "date": "8/9/2025",
                    "domain": url.split("/")[2]
                }
                main_data.append(data)
            except Exception as e:
                print(f"❌ Error scraping {url}: {str(e)}")
    except Exception as e:
        print(f"❌ Error in scrape_url: {str(e)}")
        return []
    
    print(f"📄 Scraped {len(main_data)} URLs successfully!")
    return main_data

def enhance_query_and_category(query: str) -> dict:
    """Enhance query and detect category"""
    system_msg = SystemMessage(content="""
    You are a news search expert. For the given query:
    1. Enhance it with relevant keywords for better news search
    2. Identify the main category
    
    Return in this exact format:
    Enhanced Query: [enhanced query here]
    Category: [category here]
    
    Categories: technology, business, politics, health, science, sports, entertainment, general
    """)
    
    messages = [system_msg, HumanMessage(content=f"Query: {query}")]
    response = llm.invoke(messages)
    
    # Parse the response
    lines = response.content.split('\n')
    enhanced_query = ""
    category = ""
    for line in lines:
        if line.startswith("Enhanced Query:"):
            enhanced_query = line.replace("Enhanced Query:", "").strip()
            # Remove quotes if present
            enhanced_query = enhanced_query.strip('"').strip("'")
        elif line.startswith("Category:"):
            category = line.replace("Category:", "").strip()
    
    print(f"🔧 Parsed enhanced_query: '{enhanced_query}'")
    print(f"🔧 Parsed category: '{category}'")
    return {"enhanced_query": enhanced_query, "category": category}

def filter_articles_by_content(articles, original_query, max_articles=5):
    """Filter articles based on description relevance"""

    # Format articles for AI analysis
    article_summaries = []
    for i, article in enumerate(articles):
        summary = f"""
        {i+1}. Title: {article['title']}
        Description: {article['description']}
        Source: {article['source_id']}
        """
        article_summaries.append(summary)

    articles_text = "\n".join(article_summaries)

    prompt = f"""
    Original query: "{original_query}"

    Available articles:
    {articles_text}

    Based on the titles and descriptions, which {max_articles} articles are most relevant to the query?
    Consider content relevance, not just keyword matching.

    Return only the numbers (e.g., "1,3,5,7,9").
    """

    response = llm.invoke([HumanMessage(content=prompt)])

    # Parse response to get article numbers
    try:
        # Extract numbers from response
        numbers = re.findall(r'\d+', response.content)
        selected_indices = [int(num) - 1 for num in numbers if int(num) <= len(articles)]

        # Return filtered articles
        filtered_articles = [articles[i] for i in selected_indices[:max_articles]]
        print(f"🔍 AI selected articles: {[i+1 for i in selected_indices[:max_articles]]}")
        return filtered_articles
    except Exception as e:
        print(f"❌ Error filtering articles: {e}")
        # Return first max_articles as fallback
        return articles[:max_articles]

def format_research_results(article_data):
    """Format scraped articles for LLM analysis"""
    if not article_data:
        return "No articles found."

    formatted_text = "=== NEWS RESEARCH RESULTS ===\n\n"

    for i, article in enumerate(article_data, 1):
        formatted_text += f"--- SOURCE {i} ---\n"
        formatted_text += f"Domain: {article['domain']}\n"
        formatted_text += f"Date: {article['date']}\n"
        formatted_text += f"URL: {article['url']}\n"
        # Store title if available (from filtered articles)
        if 'title' in article:
            formatted_text += f"Title: {article['title']}\n"
        formatted_text += f"Content: {article['content']}\n\n"

    formatted_text += f"=== TOTAL: {len(article_data)} SOURCES ===\n"
    return formatted_text

def researcher(state: AgentState) -> AgentState:
    """Main research function"""
    query = state["query"]
    print(f"🔍 Researching: {query}")

    # Step 1: Enhance query and get category
    try:
        enhanced_data = enhance_query_and_category(query)
        enhanced_query = enhanced_data.get("enhanced_query", query)
        category = enhanced_data.get("category", "general")
        print(f"✨ Enhanced query: '{enhanced_query}'")
        print(f"📂 Category: '{category}'")
    except Exception as e:
        print(f"❌ Error enhancing query: {e}")
        enhanced_query = query
        category = "general"

    # Step 2: Search for news with enhanced query
    try:
        search_results = news_api_search(enhanced_query, category)
        print(f"📰 Found {len(search_results)} articles")

        # Step 3: Filter articles by content relevance
        if search_results:
            filtered_articles = filter_articles_by_content(search_results, query, max_articles=5)
            print(f"🔍 Filtered to {len(filtered_articles)} relevant articles")

            # Step 4: Extract URLs and scrape content
            urls = [article['link'] for article in filtered_articles if article.get('link')]
            if urls:
                scraped_data = scrape_url(urls)
                print(f"📄 Scraped {len(scraped_data)} articles successfully")

                # Step 5: Add titles to scraped data
                for i, scraped_article in enumerate(scraped_data):
                    if i < len(filtered_articles):
                        scraped_article['title'] = filtered_articles[i].get('title', 'No title')

                # Step 6: Format results for summarizer
                formatted_results = format_research_results(scraped_data)
                state["research_results"] = formatted_results
            else:
                state["research_results"] = "No valid URLs found to scrape"
        else:
            state["research_results"] = "No articles found"

    except Exception as e:
        print(f"❌ Research error: {e}")
        state["research_results"] = f"Research failed: {str(e)}"

    return state

def summarizer(state: AgentState):
    """Summarize research results and include sources"""
    research_results = state["research_results"]

    # Use LLM WITHOUT tools for summarization
    llm_simple = ChatGroq(model="llama-3.1-8b-instant")  # No tools bound

    system_msg = SystemMessage(content="""
    You are a news analyst. Create a comprehensive summary of the research results.

    Structure your response as:
    1. A clear, engaging headline
    2. 2-3 paragraphs summarizing the key findings and trends
    3. Important details and implications

    Write in a professional but accessible tone. Focus on the most important information.
    DO NOT include sources in your summary - they will be added automatically.
    DO NOT use any tools. Just provide a clear, informative summary.
    """)

    messages = [
        system_msg,
        HumanMessage(content=f"Summarize: {research_results}")
    ]

    summary = llm_simple.invoke(messages)

    # Extract URLs from research_results to ensure they're included
    sources_section = extract_sources_from_results(research_results)

    # Combine summary with sources
    final_summary = summary.content + "\n\n" + sources_section

    return {"summary": final_summary}

def extract_sources_from_results(research_results: str) -> str:
    """Extract source URLs and titles from formatted research results"""
    sources = []
    lines = research_results.split('\n')

    current_domain = ""
    current_url = ""
    current_title = ""

    for line in lines:
        if line.startswith("Domain: "):
            current_domain = line.replace("Domain: ", "").strip()
        elif line.startswith("URL: "):
            current_url = line.replace("URL: ", "").strip()
        elif line.startswith("Title: "):
            current_title = line.replace("Title: ", "").strip()

        # When we hit a new source or end, save the current one
        if line.startswith("--- SOURCE") and current_url:
            if current_title and current_title != "No title":
                sources.append(f"• **{current_title}** - {current_domain}\n  🔗 {current_url}")
            else:
                sources.append(f"• {current_domain}\n  🔗 {current_url}")
            current_domain = ""
            current_url = ""
            current_title = ""

    # Don't forget the last source
    if current_url:
        if current_title and current_title != "No title":
            sources.append(f"• **{current_title}** - {current_domain}\n  🔗 {current_url}")
        else:
            sources.append(f"• {current_domain}\n  🔗 {current_url}")

    if sources:
        sources_text = "\n📚 **Sources for Full Articles:**\n" + "\n\n".join(sources)
        return sources_text
    else:
        return "\n📚 **Sources:** No sources available"

# Create workflow
def create_workflow():
    workflow = StateGraph(AgentState)
    workflow.add_node("researcher", researcher)
    workflow.add_node("summarizer", summarizer)
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "summarizer")
    workflow.add_edge("summarizer", END)

    return workflow.compile()

# Test functions
if __name__ == "__main__":
    print("🧪 Testing individual functions...")

    # Test 1: Enhanced query
    # print("\n=== Test 1: Enhanced Query ===")
    # result = enhance_query_and_category("what is the latest news about artificial intelligence")
    # print(f"Result: {result}")

    # Test 2: News API
    # print("\n=== Test 2: News API ===")
    # articles = news_api_search(result["enhanced_query"], result["category"])
    # print(f"Found {len(articles)} articles")

    # Test 3: Full workflow
    print("\n=== Test 3: Full Workflow ===")
    app = create_workflow()
    final_result = app.invoke({"query": "what is the latest news about artificial intelligence"})
    print( "=====================================================================")

    print(f"Final result: {final_result}")
