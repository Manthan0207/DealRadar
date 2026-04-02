# Product Buy Assistant (LangGraph + Firecrawl)

A product recommendation agent that:
- Finds shopping URLs with Tavily
- Extracts structured product data with Firecrawl
- Suggests the best place to buy using an LLM
The main implementation is in the notebook.
The Python files are helper scripts for quick terminal usage.

## Project Files
- `prod_agent.ipynb`: Interactive notebook workflow
- `buy_agent.py`: Quick-use helper module (same logic extracted for script usage)
- `run_agent.py`: Quick-use CLI wrapper
- `requirements.in`: Top-level dependencies
- `requirements.txt`: Pinned dependencies
- `.gitignore`: Ignore rules for local/dev artifacts
- `.env.example`: Environment variable template

## Prerequisites
- Python 3.10+
- API keys for OpenAI, Tavily, and Firecrawl

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your env file from the template:

```bash
cp .env.example .env
```

4. Fill in your API keys in `.env`.

## Run (Notebook)
1. Open `prod_agent.ipynb` in Jupyter/VS Code.
2. Run cells top-to-bottom.
3. Invoke:

```python
res = g.invoke({"query": "iphone 14 pro max"})
```

## Run (Quick CLI Helper)

```bash
python run_agent.py --query "Samsung Galaxy S23 Ultra"
```

## Example Output

```text
Recommendation:
Flipkart currently gives the best value for this query because it has the lowest valid price among extracted listings.

Best Product:
{
	"name": "Samsung Galaxy S23 Ultra",
	"price": 84999,
	"rating": 4.5,
	"link": "https://...",
	"source": "https://..."
}
```

## Architecture
Graph flow:

`START -> find_urls -> (fan out) scrape_data -> suggest_where_to_buy -> END`

Implementation notes:
- `products` is reduced across fan-out branches via `operator.add`.
- `scrape_data` processes one URL per fan-out task (`{"url": ...}`).
- If no valid priced products are extracted, the agent returns a safe fallback response.

