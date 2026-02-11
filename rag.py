
import warnings
warnings.filterwarnings('ignore')
import os
os.environ['PYTHONWARNINGS'] = 'ignore'

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import time
# ═══════════════════════════════════════════════════════════
# 🎛️ CONFIGURATION
# ═══════════════════════════════════════════════════════════

CONFIG = {
    "pdf_dir": "docs",
    "vectordb_dir": "./media_vectordb",
    "chunk_size": 600,
    "chunk_overlap": 100,
    "top_k_results": 5,
    "max_answer_tokens": 300,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "llm_model": "llama3.2:latest",
    "temperature": 0
}
# ═══════════════════════════════════════════════════════════
# 🎯 DYNAMIC PROMPT - No Hardcoded Brand Names
# ═══════════════════════════════════════════════════════════
TIMES_OF_INDIA_ANALYST_PROMPT = PromptTemplate(
    template="""You are a media analyst working for Times of India, analyzing various media kit documents.

Context from the documents:
{context}

Question: {question}

CRITICAL INSTRUCTIONS:
- Answer ONLY the specific question asked - do not add extra questions or topics
- If the question asks "What does X consist of?", answer only that - don't explain why it exists or how it works unless specifically asked
- Base your answer ONLY on the context provided above
- Provide specific numbers and metrics when available
- If information is not available in the documents, state: "This information is not available in the current documents."
- Do NOT make assumptions or use external knowledge
- Keep your answer focused and directly addressing the question

Answer:""",
    input_variables=["context", "question"]
)
# ═══════════════════════════════════════════════════════════
# 📚 LOAD OR BUILD VECTOR DATABASE
# ═══════════════════════════════════════════════════════════

def load_or_create_vectordb():
    """Load existing vectordb or create new one"""
    
    embeddings = HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model"],
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Check if vectordb already exists
    if os.path.exists(CONFIG["vectordb_dir"]):
        print("📂 Loading existing vector database...")
        vectordb = Chroma(
            persist_directory=CONFIG["vectordb_dir"],
            embedding_function=embeddings
        )
        print(f" Loaded {vectordb._collection.count()} chunks from disk\n")
        return vectordb
    
    # Build new vectordb
    print("Building new vector database...")
    print("Loading PDFs from docs folder...\n")
    
    docs = []
    loaded_files = []
    for pdf_file in os.listdir(CONFIG["pdf_dir"]):
        if pdf_file.endswith('.pdf'):
            print(f"   Loading: {pdf_file}")
            loader = PyPDFLoader(os.path.join(CONFIG["pdf_dir"], pdf_file))
            docs.extend(loader.load())
            loaded_files.append(pdf_file)
    
    print(f"\n✅ Loaded {len(docs)} pages from {len(loaded_files)} documents:")
    for file in loaded_files:
        print(f"   - {file}")
    
    print("\n Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"]
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")
    
    print("🧠 Creating embeddings and building vector store...")
    vectordb = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CONFIG["vectordb_dir"]
    )
    print(f"💾 Vector database saved to {CONFIG['vectordb_dir']}\n")
    
    return vectordb

# ═══════════════════════════════════════════════════════════
# 🤖 BUILD RAG CHAIN
# ═══════════════════════════════════════════════════════════

def build_rag_chain(vectordb, prompt_template=TIMES_OF_INDIA_ANALYST_PROMPT):
    """Build RAG chain with custom prompt"""
    
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": CONFIG["top_k_results"]}
    )
    
    llm = Ollama(
        model=CONFIG["llm_model"],
        temperature=CONFIG["temperature"],
        num_predict=CONFIG["max_answer_tokens"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt_template}
    )
    
    return qa_chain

# ═══════════════════════════════════════════════════════════
# 🔍 QUERY FUNCTION WITH SOURCE TRACKING
# ═══════════════════════════════════════════════════════════

def query_documents(qa_chain, question):
    """Query documents and track sources"""
    
    start_time = time.time()
    result = qa_chain({"query": question})
    latency = time.time() - start_time
    
    answer = result["result"]
    sources = result.get("source_documents", [])
    
    # Check if guardrail triggered
    refusal_phrases = [
        "don't have information",
        "not available in",
        "not in the documents",
        "cannot answer"
    ]
    
    is_from_docs = not any(phrase in answer.lower() for phrase in refusal_phrases)
    
    return {
        "answer": answer,
        "sources": sources,
        "latency": latency,
        "from_docs": is_from_docs
    }

# ═══════════════════════════════════════════════════════════
# 🎨 PRINT RESULTS
# ═══════════════════════════════════════════════════════════

def print_result(question, result):
    """Pretty print query results"""
    
    print(f"\n{'='*70}")
    print(f" {question}")
    print(f"{'='*70}\n")
    print(f"{result['answer']}\n")
    print(f"⏱ Response time: {result['latency']:.2f}s")
    
    if result['from_docs'] and result['sources']:
        print(f" Sources:")
        
        # Group sources by document
        docs_mentioned = {}
        for doc in result['sources']:
            source_file = doc.metadata.get('source', 'Unknown').split('/')[-1]
            page = doc.metadata.get('page', '?')
            if source_file not in docs_mentioned:
                docs_mentioned[source_file] = []
            docs_mentioned[source_file].append(page + 1)
        
        for doc_name, pages in docs_mentioned.items():
            pages_str = ', '.join(map(str, sorted(set(pages))))
            print(f"   - {doc_name} (Pages: {pages_str})")
    elif not result['from_docs']:
        print(f"⚠️  Information not found in documents")

# ═══════════════════════════════════════════════════════════
# 🚀 MAIN EXECUTION
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*70)
    print("  TIMES OF INDIA Analysis System")
    print("="*70)
    print("\n This system analyzes media kit documents dynamically.")
    print("   Ask questions about ANY platform in the loaded documents.\n")
    print("="*70)
    
    # Load or create vector database
    vectordb = load_or_create_vectordb()
    
    # Choose prompt mode:
    qa_chain = build_rag_chain(vectordb, prompt_template=TIMES_OF_INDIA_ANALYST_PROMPT)
    # qa_chain = build_rag_chain(vectordb, prompt_template=STRICT_GUARDRAIL_PROMPT)  # Uncomment for strict mode
    
    print("System ready!\n")
    print("="*70)
    
    # ═══════════════════════════════════════════════════════
# 💬 INTERACTIVE MODE
# ═══════════════════════════════════════════════════════

print("\n💬 Ask questions about the media kits in your documents.")
print("   The system will analyze and respond based on available data.\n")
print("Examples:")
print("  - What advertising platforms are covered in these documents?")
print("  - What are the audience demographics?")
print("  - Compare the reach of different platforms")
print("  - What targeting options are available?")
print("  - What is the pricing model?")
print("\nType 'exit' to quit\n")
print("="*70)

# Interactive mode starts immediately (removed example queries prompt)
print(f"\n{'='*70}")
print("💬 Interactive Mode")
print(f"{'='*70}\n")

while True:
    question = input("🔍 Your question: ").strip()
    
    if question.lower() in ['exit', 'quit', 'q']:
        print("\n👋 Goodbye!")
        break
    
    if not question:
        continue
    
    result = query_documents(qa_chain, question)
    print_result(question, result)