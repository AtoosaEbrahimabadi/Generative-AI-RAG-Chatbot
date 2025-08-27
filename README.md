# Generative AI RAG Chatbot

This project is a simple but powerful "Retrieval-Augmented Generation" (RAG) chatbot built with Python. The chatbot can read a local text file (`knowledge.txt`) and answer user questions based on the information contained in that document.

This demonstrates a core technique in modern AI for creating specialized assistants that can answer questions about a specific knowledge base.

---

### **Key Features**

*   **Custom Knowledge Base:** Can answer questions based on any information provided in the `knowledge.txt` file.
*   **Natural Language Interaction:** Uses Google's Gemini model to understand questions and provide conversational answers.
*   **Secure API Key Handling:** Uses a `.env` file to keep the Google AI API key safe and private.

---

### **Technologies Used**

*   **Python**
*   **LangChain:** The main framework used to connect the AI model with the data.
*   **Google Gemini:** The Large Language Model (LLM) used for generating answers.
*   **FAISS:** A library for efficient similarity search, used to find the most relevant information.

---

### **How to Run**

1.  Clone the repository.
2.  Set up a Python virtual environment and install the required packages.
3.  Create a `.env` file and add your `GOOGLE_API_KEY`.
4.  Run the script: `python chatbot.py`
