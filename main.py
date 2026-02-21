import os
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from tools import search_tool, wiki_tool, save_to_txt


# initialization .env
load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# Model
model = ChatGroq(model="llama-3.1-8b-instant")
parser = PydanticOutputParser(pydantic_object=ResearchResponse) #takes what is in model and change it using BaseModel

#prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a research assistant. 
            Step 1: Use tools to gather information and save results if needed.
            Step 2: Provide your final answer ONLY as a JSON object following the schema below.
            
            Schema:
            {format_instructions}
            
            Do not include any intro (like 'Here is the JSON') or outro text."""
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())#this use our parser to take this data and put them to our BaseModel class ResearchResponse(BaseModel)

tools = [search_tool, wiki_tool, save_to_txt]

agent = create_tool_calling_agent(
    llm=model,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can I help you with? ")
raw_response = agent_executor.invoke({"query": query})
content_to_parse = raw_response.get("output")

try:

    structured_response = parser.parse(content_to_parse)
    print("\n--- Zinterpretowana odpowiedź ---")
    print(f"Temat: {structured_response.topic}")
    print(f"Podsumowanie: {structured_response.summary}")
    print(f"Źródła: {', '.join(structured_response.sources)}")
    print(f"Użyte narzędzia: {', '.join(structured_response.tools_used)}")
    
except Exception as e:
    print(f"\nBłąd parsowania JSON: {e}")
    print(f"Surowy wynik od modelu: {content_to_parse}")