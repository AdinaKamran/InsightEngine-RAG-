import streamlit as st
import os
import time
import requests
import json
from datetime import datetime
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

# -------------------------------
# 1. GRAFANA LOKI CONFIGURATION
# -------------------------------
# REPLACE THESE with your actual details from Grafana Cloud
LOKI_URL = "https://logs-prod-028.grafana.net/loki/api/v1/push"
LOKI_USER = "1419642"  # Your Grafana User ID
LOKI_API_KEY = "glc_eyJvIjoiMTYxMDgyNSIsIm4iOiJsb2tpLXdyaXRlLXBvbGljeS1yYWdfcHJvamVjdCIsImsiOiI4Z1oyMDJGMmJjQWlKWlk1MXFyOUl2NzEiLCJtIjp7InIiOiJwcm9kLWFwLXNvdXRoLTEifX0=" # Your Grafana API Key / Password

def log_to_grafana(question, answer, duration, citations_count):
    """Sends a log entry to Grafana Cloud."""
    if "logs-prod" not in LOKI_URL:
        return # Skip if keys are not set

    # Current time in nanoseconds (required by Loki)
    ts_ns = str(int(time.time() * 1e9))
    
    # The Log Message (JSON structure is best for dashboards)
    log_entry = {
        "event": "chat_interaction",
        "question": question,
        "answer_preview": answer[:100], # Log first 100 chars
        "duration_sec": round(duration, 2),
        "citations": citations_count,
        "model": "llama-3.3-70b"
    }
    
    # Loki Payload Structure
    payload = {
        "streams": [
            {
                "stream": {
                    "app": "agentic_rag_system", 
                    "environment": "production"
                },
                "values": [
                    [ts_ns, json.dumps(log_entry)]
                ]
            }
        ]
    }

    try:
        response = requests.post(
            LOKI_URL, 
            auth=(LOKI_USER, LOKI_API_KEY), 
            json=payload, 
            headers={"Content-Type": "application/json"},
            timeout=2
        )
        if response.status_code != 204:
            print(f"⚠️ Grafana Log Failed: {response.text}")
        else:
            print("✅ Log sent to Grafana!")
    except Exception as e:
        print(f"❌ Logging Error: {e}")

# -------------------------------
# 2. APP SETUP
# -------------------------------
st.set_page_config(page_title="Research Agent", page_icon="🤖")
st.title("🤖 Agentic Research Assistant (With Citations)")
st.markdown("Ask questions. I will tell you **which paper** and **page number** the answer comes from.")

st.sidebar.header("Setup")
api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")

if not api_key:
    st.warning("⚠️ Please enter your Groq API Key in the sidebar to start.")
    st.stop()

# -------------------------------
# 3. LOAD THE BRAIN
# -------------------------------
@st.cache_resource
def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    db = FAISS.load_local("vectorstore/db_faiss", embeddings, allow_dangerous_deserialization=True)
    return db

try:
    db = load_vector_db()
    st.sidebar.success("✅ Knowledge Base Loaded")
except Exception as e:
    st.error(f"Error loading database: {e}")
    st.stop()

# -------------------------------
# 4. SETUP TOOLS
# -------------------------------
retriever = db.as_retriever(search_kwargs={"k": 4})

def retrieve_with_citations(query):
    docs = retriever.invoke(query)
    result_string = ""
    for doc in docs:
        source = doc.metadata.get("source", "Unknown").split("/")[-1]
        page = doc.metadata.get("page", 0) + 1
        result_string += f"\n[Source: {source} | Page: {page}]\nContent: {doc.page_content}\n--------------------------------"
    return result_string

retriever_tool = Tool(
    name="search_papers",
    func=retrieve_with_citations,
    description="Useful for searching your PDF library. Returns text with Source Filename and Page Number."
)

search_tool = DuckDuckGoSearchRun(name="internet_search")
tools = [retriever_tool, search_tool]

# -------------------------------
# 5. INITIALIZE AGENT
# -------------------------------
llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.3-70b-versatile", temperature=0)
prompt = hub.pull("hwchase17/react")
citation_instruction = """
IMPORTANT: If you use the 'search_papers' tool, your final answer MUST include the 
Source Filename and Page Number. Format: "Fact (paper_name.pdf, Page 2)."
"""

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# -------------------------------
# 6. CHAT INTERFACE
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.status("🧠 Agent is thinking...", expanded=True):
            start_time = time.time() # <--- Start Timer
            
            try:
                combined_input = f"{user_input}\n{citation_instruction}"
                response = agent_executor.invoke({"input": combined_input})
                result = response["output"]
                st.write(result) 
            except Exception as e:
                result = f"Error: {e}"
            
            end_time = time.time() # <--- Stop Timer
            duration = end_time - start_time
            
            # Count citations for metrics
            citations_count = result.count("[Source") + result.count(".pdf")
            
            # SEND LOGS TO GRAFANA
            log_to_grafana(user_input, result, duration, citations_count)
        
        st.markdown(f"**Answer:** {result}")
        st.caption(f"⏱️ Response: {duration:.2f}s | 📡 Logged to Grafana")
        st.session_state.messages.append({"role": "assistant", "content": result})