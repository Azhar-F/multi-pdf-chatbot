"""
rag_engine.py
-------------
The brain of the Multi-PDF chatbot.

What's NEW compared to your first project:
- Handles MULTIPLE PDFs at once (not just one)
- Tracks which answer came from which PDF file
- Conversation memory — remembers previous questions
- Cleaner, more modular code structure
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()


def get_embeddings():
    """
    Same free HuggingFace embedding model as before.
    Downloads once, cached after that.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def process_multiple_pdfs(pdf_paths: list) -> FAISS:
    """
    NEW: Takes a LIST of PDF paths instead of just one.
    Loads all PDFs, chunks them all, embeds everything
    into one single FAISS index.

    Each chunk remembers which file it came from
    using metadata — so we can tell the user
    'this answer came from file X'.
    """
    all_chunks = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=60,
        length_function=len
    )

    for pdf_path in pdf_paths:
        # Load this PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Add the filename to each document's metadata
        # so we know which file each chunk came from
        filename = os.path.basename(pdf_path)
        for doc in documents:
            doc.metadata["source_file"] = filename

        # Chunk this PDF and add to our master list
        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)

    # Embed ALL chunks from ALL PDFs into one FAISS index
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(all_chunks, embeddings)

    return vectorstore


def build_conversational_chain(vectorstore: FAISS) -> ConversationalRetrievalChain:
    """
    NEW: Uses ConversationalRetrievalChain instead of RetrievalQA.

    The difference:
    - RetrievalQA (your first project) = answers one question, forgets it
    - ConversationalRetrievalChain = remembers the whole conversation

    So if you ask "Who is the author?" then "What did he write?",
    it knows "he" refers to the author from the previous question.
    """

    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )

    # Memory stores the conversation history
    # Returns messages in a format the chain understands
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Custom prompt so the LLM stays grounded in the documents
    prompt_template = """
You are a helpful assistant. Use ONLY the provided context to answer.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."
Always mention which document the information came from if possible.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""

    PROMPT = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=prompt_template
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT}
    )

    return chain


def ask_question(chain: ConversationalRetrievalChain, question: str) -> dict:
    """
    Runs the question through the conversational chain.
    Returns the answer + which files and pages were used.
    """
    result = chain.invoke({"question": question})

    # Extract unique source files and page numbers
    sources = []
    for doc in result.get("source_documents", []):
        source_file = doc.metadata.get("source_file", "Unknown")
        page = doc.metadata.get("page", 0) + 1
        sources.append(f"{source_file} (page {page})")

    # Remove duplicates while keeping order
    unique_sources = list(dict.fromkeys(sources))

    return {
        "answer": result["answer"],
        "sources": unique_sources
    }
