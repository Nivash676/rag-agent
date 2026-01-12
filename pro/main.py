import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


GROQ_API_KEY = "groq api key"
FILE_PATH = "academic_notes.txt"

def start_groq_intelligence_system():
    
    if not os.path.exists(FILE_PATH):
        print(f"Error: {FILE_PATH} not found.")
        return

    loader = TextLoader(FILE_PATH, encoding="utf-8")
    docs = loader.load()

   
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    chunks = splitter.split_documents(docs)

    
    print("Loading local embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
 
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

  
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile", # One of the most powerful models on Groq
        temperature=0
    )

   
    template = """You are an Academic Assistant. 
    Use ONLY the following context to answer the question. 
    If the answer is not in the context, say 'Information not available in the notes.'
    
    Context: {context}
    Question: {question}
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt 
        | llm 
        | StrOutputParser()
    )

    
    print("\n--- Groq Intelligence System Active ---")
    query = input("Ask a question about your ML/DL notes: ")
    
    if query.strip():
       
        answer = rag_chain.invoke(query)
        print(f"\nANSWER:\n{answer}")
        
        
        print("\nSOURCES USED:")
        sources = retriever.invoke(query)
        for i, doc in enumerate(sources):
            print(f"[{i+1}] {doc.page_content[:120]}...")

if __name__ == "__main__":
    start_groq_intelligence_system()