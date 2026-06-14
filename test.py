import os
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent
from tools import stock_tool, news_tool
from rag import get_knowledge

llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.3,
    max_tokens=300
)

tools = [stock_tool, news_tool]

agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True
)

stock = "TCS.NS"
query = f"""
Analyze the stock {stock} using stock data, news, and financial knowledge.

Write exactly ONE paragraph of 90–110 words.

Include:
- Buy/Hold/Sell recommendation
- Reason
- Future outlook
- Risk level

Use this knowledge:
{get_knowledge(stock)}

No bullet points. No raw data.
"""

try:
    result = agent.run(query)
    print("SUCCESS")
    print(result)
except Exception as e:
    import traceback
    traceback.print_exc()
