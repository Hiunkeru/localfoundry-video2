import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings # Embeddings locales
from langchain_openai import ChatOpenAI # Cliente estándar
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Configuración de Foundry Local (LA CLAVE)
# Apuntamos a nuestro servidor local. La API Key puede ser cualquiera.
llm = ChatOpenAI(
    base_url="http://127.0.0.1:59701/v1",  # [5]
    api_key="local-dev",
    model="phi-3.5-mini-instruct-trtrtx-gpu:1", # El modelo que descargaste
    temperature=0
)

# 2. Cargar el PDF (Usa un PDF de ejemplo, ej: "manual_nevera.pdf")
print("Cargando documento...")
loader = PyPDFLoader("ejemplo.pdf")
docs = loader.load()

# 3. Trocear el documento
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = text_splitter.split_documents(docs)

# 4. Crear vectores (Embeddings locales para privacidad total)
print("Creando base de datos vectorial...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

# 5. Crear la cadena de preguntas y respuestas con LCEL (LangChain Expression Language)
retriever = vectorstore.as_retriever()
prompt = ChatPromptTemplate.from_template("""Responde la pregunta basándote en el siguiente contexto:

Contexto: {context}

Pregunta: {question}

Respuesta:""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 6. Preguntar
pregunta = "¿Que dice el documento sobre los PDF?"
print(f"Pregunta: {pregunta}")
respuesta = qa_chain.invoke(pregunta)
print(f"Respuesta: {respuesta}")
