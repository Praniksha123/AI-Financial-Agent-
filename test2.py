import os
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI

try:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=300
    )
    result = llm.invoke("Hello, are you working?")
    print("SUCCESS")
    print(result.content)
except Exception as e:
    import traceback
    traceback.print_exc()
