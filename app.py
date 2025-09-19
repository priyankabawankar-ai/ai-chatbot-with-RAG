import streamlit as st
from backend import create_vector_store, get_qa_chain

st.set_page_config(page_title="AI Chatbot with RAG", layout="wide")
st.title("🤖 AI Chatbot with RAG")

# Load vector DB (you can replace with uploaded files later)
vectorstore = create_vector_store("data/sample.pdf")
qa_chain = get_qa_chain(vectorstore)

query = st.text_input("Ask me anything about the document:")

if query:
    response = qa_chain({"query": query})
    st.markdown("### ✅ Answer:")
    st.write(response["result"])

    with st.expander("📄 Source Documents"):
        for doc in response["source_documents"]:
            st.write(doc.page_content[:300] + "...")
