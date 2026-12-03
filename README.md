# AI Document Question Answering Chatbot

## Project Overview
AI Document Question Answering Chatbot is an intelligent document-based question-answering system developed using LangChain, Hugging Face Embeddings, and FAISS Vector Database.

The system allows users to retrieve relevant information from text documents by asking questions in natural language. It uses text splitting, embedding generation, and semantic similarity search to identify relevant content and provide context-based answers.

## Key Features
- Document Loading: Loads text documents for processing.
- Text Splitting: Divides large documents into smaller chunks using Recursive Character Text Splitter.
- Text Embeddings: Converts text into numerical vectors using Hugging Face Embedding Models.
- Vector Storage: Stores document embeddings using FAISS Vector Database.
- Semantic Search: Retrieves relevant document chunks based on user queries.
- Question Answering: Helps users find information from their documents.

## Technology Stack
- **Programming Language:** Python
- **Framework:** LangChain
- **Embedding Model:** Hugging Face (all-MiniLM-L6-v2)
- **Vector Database:** FAISS
- **Libraries:** langchain-community, langchain-text-splitters, langchain-huggingface, sentence-transformers

## Project Workflow

1. Load the input text document.
2. Split the document into smaller chunks.
3. Generate embeddings for each chunk.
4. Store the embeddings in the FAISS vector database.
5. Perform similarity search for user queries.
6. Retrieve relevant information from the document.

## Installation and Setup

### 1. Clone the Repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory
```bash
cd AI-Document-QA-Chatbot
```

### 3. Install Required Libraries
```bash
pip install langchain langchain-community langchain-text-splitters langchain-huggingface sentence-transformers faiss-cpu
```

### 4. Run the Project
Open the Jupyter Notebook and execute the cells step by step.

## Project Structure
```text
AI-Document-QA-Chatbot/
│
├── cppData.txt
├── document_chatbot.ipynb
├── README.md
└── requirements.txt
```

## Learning Outcomes
- Understanding document loading and processing.
- Working with LangChain components.
- Understanding text embeddings and vector representations.
- Implementing semantic similarity search.
- Working with FAISS Vector Database.
- Building the foundation of Retrieval-Augmented Generation (RAG) applications.

## Future Enhancements
- Support for PDF and DOCX documents.
- Integration with Large Language Models (LLMs).
- Development of an interactive Streamlit interface.
- Conversation history and multi-document support.

## Author
**Deepika Mishra**

B.Tech Computer Science Engineering (AI & ML)

GitHub: https://github.com/DeepikaMishra1

LinkedIn: https://linkedin.com/in/deepika-mishra-03542b309

---

*This project is developed for learning and exploring document-based AI applications using LangChain and vector databases
