import os
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq


load_dotenv()




model = ChatGroq(model="llama-3.1-8b-instant")
response = model.invoke("What is Wicca")
print(response)