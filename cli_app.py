import os
import sys

print("------------------------------------------------------------------")
print("1. ⏳ Starting up... (If this hangs, your computer is thinking)")

# Heavy imports often freeze the screen for a few seconds, so we print first
print("2. 📦 Importing AI Libraries (This can take 10-20 seconds)...")
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools.retriever import create_retriever_tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

print("3. ✅ Libraries Imported Successfully!")

# 1. SETUP API KEY
api_key = input("\n🔑 Enter your Groq API Key (Right Click to Paste): ")
if not api_key:
    print("❌ No Key provided. Exiting.")
    sys.exit()

os.environ["GROQ_API_KEY"] = api_key

# 2. LOAD KNOWLEDGE BASE
print("\n4. 🧠 Loading the Vector Database (The 'Brain')...")
try:
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    # Load the FAISS DB
    db = FAISS.load_local("vectorstore/db_faiss", embeddings, allow_dangerous_deserialization=True)
    print("   ✅ Knowledge Base Loaded!")
except Exception as e:
    print(f"   ❌ Error loading database: {e}")
    print("   (Did you run create_knowledge_base.py first?)")
    sys.exit()

# 3. SETUP TOOLS
print("5. 🛠️  Configuring Search Tools...")
retriever = db.as_retriever(search_kwargs={"k": 3})
retriever_tool = create_retriever_tool(
    retriever,
    "search_papers",
    "Search for detailed information about Low Resource NLP, RAG, and Fine-Tuning in the document library."
)
search_tool = DuckDuckGoSearchRun(name="internet_search")
tools = [retriever_tool, search_tool]

# 4. SETUP AGENT
print("6. 🤖 Waking up the Llama 3 Agent...")
llm = ChatGroq(model_name="llama3-8b-8192", temperature=0)
prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# 5. CHAT LOOP
print("\n" + "="*50)
print("🚀 SYSTEM READY! (Type 'exit' to quit)")
print("="*50 + "\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    
    if user_input.strip() == "":
        continue

    try:
        print("\n🤖 Thinking...\n")
        response = agent_executor.invoke({"input": user_input})
        print(f"\nAnswer: {response['output']}\n")
        print("-" * 50)
    except Exception as e:
        print(f"❌ Error: {e}")