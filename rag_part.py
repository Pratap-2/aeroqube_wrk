import warnings
import os
import logging
import json
import asyncio
from datetime import datetime
from typing import Dict, List, Any, Optional, TypedDict, Literal
import pandas as pd
import streamlit as st
import requests
from enum import Enum

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
logging.getLogger("transformers").setLevel(logging.ERROR)

# Core imports
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing_extensions import Annotated
from dotenv import load_dotenv

# Vanna AI imports
from vanna.openai import OpenAI_Chat
from vanna.chromadb import ChromaDB_VectorStore

load_dotenv()

# User Access Control Classes
class UserType(str, Enum):
    CRM = "crm"
    EXPLORE = "explore"

class CRMRole(str, Enum):
    USER = "user"
    ADMIN = "admin"
    MANAGER = "manager"

# ---- Role helpers (added) ----
def can_upload_docs(user_context):
    """Only CRM Admins are allowed to upload/ingest documents."""
    try:
        return (
            user_context is not None and
            user_context.get("type") == UserType.CRM and
            user_context.get("crm_role") == CRMRole.ADMIN
        )
    except Exception:
        return False


class UserContext(TypedDict):
    type: UserType
    uid: Optional[str]
    company_id: Optional[str]
    crm_role: Optional[CRMRole]

class SecurityError(Exception):
    """Custom exception for security-related errors"""
    pass

# Global Configuration
CONFIG = {
    "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY"),
    "openai_api_key": os.getenv("OPENAI_API_KEY"),
    "json_storage_file": "query_responses.json",
    "user_sessions_file": "user_sessions.json"
}

# Security and Access Control Functions
def validate_user_context(user_context: UserContext) -> bool:
    """Validate user context and enforce security rules"""
    try:
        # Type validation
        if user_context["type"] not in [UserType.CRM, UserType.EXPLORE]:
            raise SecurityError("Invalid user type")
        
        # CRM user validation
        if user_context["type"] == UserType.CRM:
            if not user_context.get("uid"):
                raise SecurityError("Invalid User ID - CRM users must provide UID")
            
            if not user_context.get("crm_role"):
                raise SecurityError("CRM role is required for CRM users")
            
            if user_context["crm_role"] not in [CRMRole.USER, CRMRole.ADMIN, CRMRole.MANAGER]:
                raise SecurityError("Invalid CRM role")
            
            # Admin/Manager need company_id
            if user_context["crm_role"] in [CRMRole.ADMIN, CRMRole.MANAGER,CRMRole.USER]:
                if not user_context.get("company_id"):
                    raise SecurityError("Company ID is required for admin/manager/user roles")
        
        return True
        
    except SecurityError:
        raise
    except Exception as e:
        raise SecurityError(f"User context validation failed: {str(e)}")

def save_user_session(session_id: str, user_context: UserContext):
    """Save user session to file"""
    try:
        sessions = load_user_sessions()
        sessions[session_id] = {
            **user_context,
            "last_active": datetime.now().isoformat(),
            "created_at": datetime.now().isoformat() if session_id not in sessions else sessions[session_id].get("created_at")
        }
        
        # 🔹 Updated encoding
        with open(CONFIG["user_sessions_file"], 'w', encoding='utf-8') as f:
            json.dump(sessions, f, indent=2, ensure_ascii=False)
            
    except Exception as e:
        st.error(f"Failed to save user session: {e}")


def load_user_sessions() -> Dict:
    """Load user sessions from file"""
    try:
        if os.path.exists(CONFIG["user_sessions_file"]):
            # 🔹 Updated encoding
            with open(CONFIG["user_sessions_file"], 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    except Exception:
        return {}



def get_user_context(session_id: str) -> Optional[UserContext]:
    """Get user context from session"""
    sessions = load_user_sessions()
    session_data = sessions.get(session_id)
    
    if session_data:
        return UserContext(
            type=session_data.get("type"),
            uid=session_data.get("uid"),
            company_id=session_data.get("company_id"),
            crm_role=session_data.get("crm_role")
        )
    return None

# Initialize LLMs
def initialize_llms():
    """Initialize language models with error handling"""
    try:
        anthropic_llm = ChatAnthropic(
            model="claude-3-haiku-20240307",
            temperature=0,
            max_tokens=300
        )
        
        openai_llm = ChatOpenAI(
            openai_api_key=CONFIG["openai_api_key"],
            model="gpt-4",
            temperature=0
        )
        
        return anthropic_llm, openai_llm
    except Exception as e:
        st.error(f"Error initializing LLMs: {e}")
        return None, None


def read_docx_with_python_docx(file_path):
    """Read .docx files using python-docx library"""
    try:
        import docx
        doc = docx.Document(file_path)
        content = ""
        
        # Extract paragraphs
        for paragraph in doc.paragraphs:
            content += paragraph.text + "\n"
        
        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    content += cell.text + " "
                content += "\n"
        
        return content.strip()
    except Exception as e:
        st.error(f"Error reading .docx file: {e}")
        return None

def read_txt_file(file_path):
    """Read plain text files"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        return content.strip()
    except Exception as e:
        st.error(f"Error reading .txt file: {e}")
        return None

def load_documents(file_path: str):
    """Load documents from PDF, JSON, DOCX, or TXT file into the vector store"""
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    import PyPDF2
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Initialize embedding
    try:
        embedding = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=CONFIG["openai_api_key"]
        )
    except Exception as e:
        st.error(f"Error initializing embeddings: {e}")
        return None

    try:
        content = ""
        
        if file_path.endswith('.pdf'):
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        content += page_text
                        
        elif file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                content = json.dumps(data, indent=2)
                
        elif file_path.endswith('.docx'):
            content = read_docx_with_python_docx(file_path)
            if not content:
                raise ValueError("Could not extract content from DOCX file")
                
        elif file_path.endswith('.txt'):
            content = read_txt_file(file_path)
            if not content:
                raise ValueError("Could not extract content from TXT file")
                
        else:
            raise ValueError("Supported formats: PDF, JSON, DOCX, TXT files")

        # Check if content was extracted successfully
        if not content or len(content.strip()) == 0:
            raise ValueError("No content could be extracted from the file")

        # Create text chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_text(content)

        if not splits:
            raise ValueError("No text chunks were created from the content")

        # Create vector store
        vector_store = FAISS.from_texts(splits, embedding)
        return vector_store, len(splits)

    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        return None, 0

def load_multiple_documents(uploaded_files):
    """Load multiple documents into the same vector store"""
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    import PyPDF2
    import tempfile
    
    # Initialize embedding
    try:
        embedding = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=CONFIG["openai_api_key"]
        )
    except Exception as e:
        st.error(f"Error initializing embeddings: {e}")
        return None, 0
    
    all_texts = []
    all_metadatas = []
    processed_files = []
    
    for uploaded_file in uploaded_files:
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name
            
            # Extract content based on file type
            content = ""
            file_name = uploaded_file.name
            
            if file_name.endswith('.pdf'):
                with open(tmp_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            content += page_text
                            
            elif file_name.endswith('.json'):
                with open(tmp_path, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                    content = json.dumps(data, indent=2)
                    
            elif file_name.endswith('.docx'):
                content = read_docx_with_python_docx(tmp_path)
                
            elif file_name.endswith('.txt'):
                content = read_txt_file(tmp_path)
            
            # Clean up temp file
            os.unlink(tmp_path)
            
            if content:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                    length_function=len,
                    separators=["\n\n", "\n", " ", ""]
                )
                splits = text_splitter.split_text(content)
                
                # Add metadata for each chunk
                for split in splits:
                    all_texts.append(split)
                    all_metadatas.append({"source": file_name})
                
                processed_files.append(f"{file_name}: {len(splits)} chunks")
                
        except Exception as e:
            st.warning(f"Error processing {uploaded_file.name}: {e}")
            continue
    
    if all_texts:
        vector_store = FAISS.from_texts(all_texts, embedding, metadatas=all_metadatas)
        return vector_store, len(all_texts), processed_files
    else:
        return None, 0, []

# RAG Query Processing for Documents
def process_document_query(question: str, vector_store, session_id: str = "doc_session") -> dict:
    """Process queries against document vector store using RAG approach"""
    anthropic_llm, _ = initialize_llms()
    
    if not anthropic_llm or not vector_store:
        return {"success": False, "response": "Document processing system not available.", "context": ""}

    try:
        docs = vector_store.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant context found."

        response_prompt = ChatPromptTemplate.from_template(
            """You are a document analysis assistant specializing in RAG responses.

            Query: {original_query}

            Document Context from Knowledge Base:
            {context}

            Provide a helpful, accurate response about the document content.
            Stay focused on document analysis. Be comprehensive but concise.

            Response:"""
        )
        response_chain = response_prompt | anthropic_llm | StrOutputParser()
        response = response_chain.invoke({"original_query": question, "context": context})

        # Store in JSON (append instead of overwrite)
        query_data = {
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "type": "document_rag",
            "original_query": question,
            "context": context,
            "final_response": response
        }
        try:
            existing = []
            if os.path.exists(CONFIG["json_storage_file"]):
                with open(CONFIG["json_storage_file"], "r", encoding="utf-8") as f:
                    existing = json.load(f)
            existing.append(query_data)
            with open(CONFIG["json_storage_file"], "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)
        except Exception as e:
            st.warning(f"Failed to save to JSON: {e}")

        return {"success": True, "response": response, "context": context}

    except Exception as e:
        return {"success": False, "response": f"Error processing document query: {str(e)}", "context": ""}


# Enhanced Streamlit Interface
def main():
    """Enhanced Streamlit interface with security controls"""
    st.set_page_config(page_title="Secure AI Chat Assistant", page_icon="🔒", layout="wide")

    # ✅ Ensure all session state keys exist before use (single source of truth)
    defaults = {
        'user_authenticated': False,
        'user_context': None,
        # dicts keyed by company_id
        'company_vector_stores': {},   # { company_id: FAISS vector store }
        'company_doc_infos': {},       # { company_id: str | list[str] }
        'current_session_id': f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'doc_query': "",
        'doc_session_id': None
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default

    
    
    # Initialize session state
    if 'user_authenticated' not in st.session_state:
        st.session_state.user_authenticated = False
    if 'user_context' not in st.session_state:
        st.session_state.user_context = None
    # Shared, admin-managed vector store (company-wide)
    if 'company_vector_stores' not in st.session_state:
        st.session_state.company_vector_stores = {}
    if 'company_doc_infos' not in st.session_state:
        st.session_state.company_doc_infos = {}
    if 'current_session_id' not in st.session_state:
        st.session_state.current_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Authentication Section
    # Authentication Section
    if not st.session_state.user_authenticated:
        st.title("🔐 Secure Login")
        st.markdown("Please authenticate to access the AI Query Assistant")

        with st.form("login_form"):
            st.subheader("User Authentication")

            col1, col2 = st.columns(2)

            with col1:
                # Set default selection to None so user has to choose
                user_type = st.selectbox(
                    "User Type*",
                    options=[None, UserType.EXPLORE, UserType.CRM],
                    format_func=lambda x: (
                        "— Select User Type —" if x is None 
                        else "🔍 Explore User" if x == UserType.EXPLORE 
                        else "👔 CRM User"
                    )
                )

                session_id = st.text_input(
                    "Session ID*",
                    value=st.session_state.get("current_session_id", ""),
                    help="Unique identifier for your session"
                )

            with col2:
                uid = None
                company_id = None
                crm_role = None

                # Show CRM-only fields dynamically
                if user_type == UserType.CRM:
                    uid = st.text_input("User ID*", help="Your CRM user identifier")
                    company_id = st.text_input("Company ID*", help="Your company identifier")
                    crm_role = st.selectbox(
                        "CRM Role*",
                        options=[CRMRole.USER, CRMRole.ADMIN, CRMRole.MANAGER],
                        format_func=lambda x: f"👤 {x.title()}"
                    )

            st.markdown("---")
            submitted = st.form_submit_button("🚀 Login", type="primary")

            if submitted:
                if user_type is None:
                    st.error("❌ Please select a User Type before logging in.")
                else:
                    try:
                        user_context = UserContext(
                            type=user_type,
                            uid=uid,
                            company_id=company_id,
                            crm_role=crm_role
                        )

                        # Validate user context
                        validate_user_context(user_context)

                        # Save to session state
                        st.session_state.user_authenticated = True
                        st.session_state.user_context = user_context
                        st.session_state.current_session_id = session_id

                        # Save user session
                        save_user_session(session_id, user_context)

                        st.success("✅ Authentication successful!")
                        st.rerun()

                    except SecurityError as e:
                        st.error(f"❌ Authentication failed: {e}")
                    except Exception as e:
                        st.error(f"❌ Unexpected error: {e}")

        return

    # Main Application Interface
    st.title("🔒 Secure AI Query Assistant")

    # Sidebar user profile
    user_context = st.session_state.user_context
    with st.sidebar:
        st.header("👤 User Profile")
        st.info(f"**Type:** {user_context['type'].title()}")
        if user_context['type'] == UserType.CRM:
            st.info(f"**Role:** {user_context['crm_role'].title()}")
            st.info(f"**User ID:** {user_context['uid']}")
            if user_context['company_id']:
                st.info(f"**Company ID:** {user_context['company_id']}")
        st.info(f"**Session:** {st.session_state.current_session_id}")

        if st.button("🔓 Logout"):
            st.session_state.user_authenticated = False
            st.session_state.user_context = None
            st.rerun()

    # Welcome message
    st.markdown(f"Welcome! You are logged in as **{user_context['type'].title()} User**")

    # Tabs (Tab 1 removed)
    tab2, tab3 = st.tabs(["📄 Document Analysis", "📈 Analytics"])

    # --- TAB 2: Document Analysis ---
    with tab2:
        if user_context['type'] != UserType.CRM:
            st.info("Document analysis is only available to CRM users.")
            st.stop()

        st.header("📄 Document Analysis Assistant")

        is_admin = can_upload_docs(user_context)

        # Admin upload section
        st.subheader("📁 Upload Documents")
        if is_admin:
            st.markdown("You are an **Admin**. Upload documents for your company; everyone can chat on them.")
            uploaded_files = st.file_uploader(
                "Choose files",
                type=['pdf', 'docx', 'txt', 'json'],
                accept_multiple_files=True,
                help="Supported formats: PDF, DOCX, TXT, JSON"
            )

            if uploaded_files and st.button("📚 Process Documents", type="primary"):
                # require company_id for CRM Admins
                company_id = st.session_state.user_context.get("company_id")
                if not company_id:
                    st.error("Cannot determine company. Please log in again.")
                    st.stop()

                with st.spinner("Processing documents..."):
                    if len(uploaded_files) == 1:
                        import tempfile
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_files[0].name.split('.')[-1]}") as tmp_file:
                            tmp_file.write(uploaded_files[0].read())
                            tmp_path = tmp_file.name

                        vector_store, chunk_count = load_documents(tmp_path)
                        os.unlink(tmp_path)

                        if vector_store:
                            # ✅ store per company
                            st.session_state.company_vector_stores[company_id] = vector_store
                            st.session_state.company_doc_infos[company_id] = f"Processed {uploaded_files[0].name}: {chunk_count} chunks"
                            st.success(f"✅ Document processed successfully! Created {chunk_count} text chunks.")
                        else:
                            st.error("❌ Failed to process document.")
                    else:
                        vector_store, total_chunks, processed_info = load_multiple_documents(uploaded_files)
                        if vector_store:
                            # ✅ store per company
                            st.session_state.company_vector_stores[company_id] = vector_store
                            st.session_state.company_doc_infos[company_id] = processed_info
                            st.success(f"✅ Documents processed successfully! Total chunks: {total_chunks}")
                            for info in processed_info:
                                st.info(f"📄 {info}")
                        else:
                            st.error("❌ Failed to process documents.")

        else:
            st.info("Only **CRM Admins** can upload documents. You can still **chat** on documents uploaded by your Admin.")

        # Document query interface
        st.subheader("💬 Ask Questions About Company Documents")

        # Determine current company_id (only CRM users can see company docs)
        current_company_id = None
        if user_context['type'] == UserType.CRM:
            current_company_id = user_context.get('company_id')

        # Pull the vector store for this company only
        company_store = None
        if current_company_id:
            company_store = st.session_state.company_vector_stores.get(current_company_id)

        if company_store is None:
            st.warning("No documents have been uploaded by an Admin yet for your company. Please ask your Admin to upload.")
        else:
            # company-specific doc info
            company_doc_info = st.session_state.company_doc_infos.get(current_company_id)
            if company_doc_info:
                with st.expander("📋 Document Information"):
                    if isinstance(company_doc_info, list):
                        for info in company_doc_info:
                            st.write(f"• {info}")
                    else:
                        st.write(company_doc_info)

            col1, col2 = st.columns([2, 1])
            with col1:
                doc_question = st.text_area(
                    "Ask about your company documents:",
                    placeholder="e.g., Summarize safety requirements in the latest uploads",
                    height=100,
                    key="doc_query"
                )
                doc_session_id = st.text_input(
                    "Document Session ID",
                    value=f"doc_{st.session_state.current_session_id}"
                )

                if st.button("🔍 Analyze Documents", type="primary"):
                    if doc_question.strip():
                        with st.spinner("Analyzing documents..."):
                            result = process_document_query(
                                doc_question,
                                company_store,  # ✅ use company-specific store
                                doc_session_id
                            )
                        if result["success"]:
                            st.success("Analysis completed!")
                            st.subheader("📋 Response")
                            st.write(result["response"])
                            with st.expander("View Retrieved Context"):
                                st.text_area("Context:", value=result["context"], height=200)
                        else:
                            st.error(f"Error: {result['response']}")
                    else:
                        st.warning("Please enter a question!")
            with col2:
                st.subheader("💡 Document Query Examples")
                doc_examples = [
                    "What are the main topics?",
                    "Summarize the key points",
                    "What are the conclusions?",
                    "List important dates or numbers",
                    "What recommendations are made?"
                ]
                for example in doc_examples:
                    if st.button(example, key=f"doc_ex_{hash(example)}"):
                        st.session_state.doc_query = example
                        st.rerun()


    # --- TAB 3: Analytics ---
    with tab3:
        st.header("📈 Analytics & Query History")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 Session Statistics")
            if os.path.exists(CONFIG["json_storage_file"]):
                # 🔹 Updated encoding
                with open(CONFIG["json_storage_file"], 'r', encoding='utf-8') as f:
                    all_queries = json.load(f)

                session_queries = [q for q in all_queries if q.get('session_id') == st.session_state.current_session_id]
                st.metric("Total Queries This Session", len(session_queries))
                st.metric("Total System Queries", len(all_queries))
                secure_queries = [q for q in session_queries if q.get('security_applied', False)]
                st.metric("Secure Queries", len(secure_queries))
            else:
                st.metric("Total Queries", 0)

        with col2:
            st.subheader("🔍 Query History")
            if st.button("📜 View Recent Queries"):
                if os.path.exists(CONFIG["json_storage_file"]):
                    # 🔹 Updated encoding
                    with open(CONFIG["json_storage_file"], 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    session_queries = [q for q in data if q.get('session_id') == st.session_state.current_session_id]
                    recent_queries = session_queries[-10:]
                    for i, query in enumerate(reversed(recent_queries)):
                        with st.expander(f"Query {len(recent_queries)-i}: {query.get('original_query', 'N/A')[:50]}..."):
                            st.json({
                                "timestamp": query.get('timestamp'),
                                "query": query.get('original_query'),
                                "security_applied": query.get('security_applied', False),
                                "type": query.get('type', 'sql')
                            })
                else:
                    st.info("No query history found.")

    # Footer
    st.markdown("---")
    st.markdown("🔒 **Secure AI Query Assistant** - Powered with enterprise-grade security")

if __name__ == "__main__":
    # Check if running in Streamlit
    main()
    
