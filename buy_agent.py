from __future__ import annotations

import json
import importlib
import operator
from typing import Annotated, Any, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_community.tools import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel


class Product(TypedDict, total=False):
    name: str
    price: float
    rating: float
    link: str
    source: str


class AgentState(TypedDict, total=False):
    query: str
    urls: List[str]
    products: Annotated[List[Product], operator.add]
    best_product: Optional[Product]
    response: str


class ProductSuggestion(BaseModel):
    best_product: Optional[Product]
    response: str


def _create_firecrawl_client() -> Any:
    firecrawl_module = importlib.import_module("firecrawl")
    return firecrawl_module.Firecrawl()


def build_search_query(query: str) -> str:
    return (
        f"{query} price India Flipkart Amazon Croma "
        "RelianceDigital VijaySales TataCliq JioMart UnicornStore buy"
    )


def find_urls(state: AgentState, tavily: Optional[TavilySearchResults] = None) -> dict:
    tavily = tavily or TavilySearchResults(max_results=5)
    query = state["query"]
    results = tavily.run(build_search_query(query))

    urls: List[str] = []
    if isinstance(results, list):
        urls = [res.get("url") for res in results if isinstance(res, dict) and res.get("url")]

    return {"urls": urls}


def fan_out_urls(state: AgentState) -> List[Send]:
    urls = state.get("urls", [])
    return [Send("scrape_data", {"url": url}) for url in urls]


def scrape_data(state: dict, firecrawl_client: Optional[Any] = None) -> dict:
    url = state["url"]
    products: List[Product] = []
    firecrawl_client = firecrawl_client or _create_firecrawl_client()

    schema = {
        "type": "object",
        "properties": {
            "products": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "price": {"type": "integer"},
                        "rating": {"type": "number"},
                        "link": {"type": "string"},
                    },
                    "required": ["name", "price", "link"],
                },
            }
        },
    }

    try:
        extracted_data = firecrawl_client.extract(
            urls=[url],
            schema=schema,
            prompt="Extract product name, numeric price, rating (if available), and product link.",
        )

        if extracted_data and getattr(extracted_data, "data", None) and "products" in extracted_data.data:
            for product in extracted_data.data["products"]:
                if isinstance(product, dict):
                    product["source"] = url
                    products.append(product)
    except Exception:
        # In agent mode we prefer resilient fallback over hard failure.
        return {"products": []}

    return {"products": products}


def suggest_where_to_buy(state: AgentState, llm: ChatOpenAI) -> dict:
    products = state.get("products", [])
    valid_products = [
        p
        for p in products
        if isinstance(p, dict)
        and p.get("name")
        and p.get("link")
        and isinstance(p.get("price"), (int, float))
    ]

    if not valid_products:
        return {
            "best_product": None,
            "response": "No products with valid name/link/price were found.",
        }

    llm_best_product = llm.with_structured_output(ProductSuggestion)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert shopping assistant.

Your task is to choose exactly one best product from the provided product list.
You MUST evaluate all products in the list before making a decision.

Decision priority:
1. Lower price is the primary factor.
2. Higher rating is a secondary factor when available.
3. Prefer trusted sellers/sources when value is close.
4. Reject suspicious or incomplete product records.

Output rules:
- best_product must be one of the exact product objects from the input list.
- Do not invent products or fields.
- response should be concise (2-4 lines) and compare the chosen product with alternatives.
""",
            ),
            (
                "human",
                """User query: {query}

Products JSON (evaluate ALL entries):
{products_json}

Select the best option from this list and explain why.""",
            ),
        ]
    )

    res = llm_best_product.invoke(
        prompt.format_messages(
            query=state.get("query", ""),
            products_json=json.dumps(valid_products, ensure_ascii=True),
        )
    )

    selected = res.best_product if isinstance(res.best_product, dict) else None
    if selected not in valid_products:
        selected = min(valid_products, key=lambda p: p["price"])
        return {
            "best_product": selected,
            "response": "Selected the lowest valid priced option as a safe fallback because model output was not a direct match from the provided list.",
        }

    return {
        "best_product": selected,
        "response": res.response,
    }


def build_graph(llm: Optional[ChatOpenAI] = None, firecrawl_client: Optional[Any] = None):
    llm = llm or ChatOpenAI(model="gpt-4o-mini")

    def find_urls_node(state: AgentState) -> dict:
        return find_urls(state)

    def scrape_data_node(state: dict) -> dict:
        return scrape_data(state, firecrawl_client=firecrawl_client)

    def suggest_node(state: AgentState) -> dict:
        return suggest_where_to_buy(state, llm=llm)

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("find_urls", find_urls_node)
    graph_builder.add_node("scrape_data", scrape_data_node)
    graph_builder.add_node("suggest_where_to_buy", suggest_node)

    graph_builder.add_edge(START, "find_urls")
    graph_builder.add_conditional_edges("find_urls", fan_out_urls, ["scrape_data"])
    graph_builder.add_edge("scrape_data", "suggest_where_to_buy")
    graph_builder.add_edge("suggest_where_to_buy", END)

    return graph_builder.compile()


def run_query(query: str, model: str = "gpt-4o-mini") -> dict:
    load_dotenv(override=True)
    llm = ChatOpenAI(model=model)
    firecrawl_client = _create_firecrawl_client()
    graph = build_graph(llm=llm, firecrawl_client=firecrawl_client)
    return graph.invoke({"query": query})
