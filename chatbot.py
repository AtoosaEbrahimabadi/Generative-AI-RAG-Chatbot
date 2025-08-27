import os
from dotenv import load_dotenv

# We will use the Chat Model, which is newer and more stable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA

def main():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("Error: GOOGLE_API_KEY not found. Please check your .env file.")
        return

    print("Google API Key Loaded Successfully.")

    try:
        loader = TextLoader('knowledge.txt', encoding='utf-8')
        documents = loader.load()
        print("Knowledge base loaded.")

        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        docs = text_splitter.split_documents(documents)
        print("Knowledge base split into chunks.")

        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
        db = FAISS.from_documents(docs, embeddings)
        print("Vector database created.")

        # --- THIS IS THE KEY CHANGE ---
        # We are using a newer Chat Model and a different, more available model name.
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", google_api_key=api_key, temperature=0.3)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=db.as_retriever()
        )
        print("QA Chain is ready. You can now ask questions.")
        print("-" * 30)

        while True:
            query = input("Ask a question about the towns (or type 'exit' to quit): ")
            if query.lower() == 'exit':
                break
            
            response = qa_chain.invoke(query)
            print("\nAnswer:", response['result'])
            print("-" * 30)

    except Exception as e:
        # This will give us a more detailed error message if something still goes wrong
        print(f"\n--- An Error Occurred ---")
        print(f"Error Details: {e}")
        print("--------------------------")

if __name__ == "__main__":
    main()