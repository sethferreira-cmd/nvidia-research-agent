import os
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

from tools import search_tool, wiki_tool, save_tool

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


llm = ChatNVIDIA(
    model="meta/llama-3.3-70b-instruct",
    api_key=os.environ.get("NVIDIA_API_KEY"),
    temperature=0.2,
    timeout=120,
    disable_streaming=True,
)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """ 
            You are a research assistant that will help generate a research paper. 
            Answer the user query and use the necessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())
          
tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

if __name__ == "__main__":
    query = input("What can I help you with? ")

    try:
        raw_response = agent_executor.invoke({"query": query})
    except Exception as e:
        print(f"\nSomething went wrong talking to the model: {e}")
        raise SystemExit(1)

    try:
        structured_response = parser.parse(raw_response.get("output"))
        print(structured_response)
    except Exception as e:
        print("Error parsing response:", e)
        print("Raw Response:", raw_response)