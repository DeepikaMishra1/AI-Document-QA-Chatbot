
from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant, please respond to the question asked"),
    ("human", "Question: {question}")
])

# Streamlit Framework
st.title("This is my first chatbot using ollama and Gemma2:2b")

input_text = st.text_input("Ask question to my GPT")

# Ollama model Integration
llm = Ollama(model="gemma2:2b")

# Output Parser
output_parser = StrOutputParser()

# Create Chain
chain = prompt | llm | output_parser

# Get Response
if input_text:
    st.write(chain.invoke({"question": input_text}))
