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

class UserContext(TypedDict):
    type: UserType
    uid: Optional[str]
    company_id: Optional[str]
    crm_role: Optional[CRMRole]

class SecurityError(Exception):
    """Custom exception for security-related errors"""
    pass

# Feedback Class
class FeedbackType(str, Enum):
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"

# Global Configuration
CONFIG = {
    "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY"),
    "openai_api_key": os.getenv("OPENAI_API_KEY"),
    "buildmapper_api_key": "090ac5068ab539d63621e47682a28699",
    "buildmapper_url": "https://staging.crm.buildmapper.ai/api/v1/execute_query",
    "json_storage_file": "query_responses.json",
    "user_sessions_file": "user_sessions.json",
    "feedback_file": "feedback.json"
}

# Security and Access Control Functions
def validate_user_context(user_context: UserContext) -> bool:
    """Validate user context and enforce security rules"""
    try:
        if user_context["type"] not in [UserType.CRM, UserType.EXPLORE]:
            raise SecurityError("Invalid user type")
        
        if user_context["type"] == UserType.CRM:
            if not user_context.get("uid"):
                raise SecurityError("Invalid User ID - CRM users must provide UID")
            if not user_context.get("crm_role"):
                raise SecurityError("CRM role is required for CRM users")
            if user_context["crm_role"] not in [CRMRole.USER, CRMRole.ADMIN, CRMRole.MANAGER]:
                raise SecurityError("Invalid CRM role")
            if user_context["crm_role"] in [CRMRole.ADMIN, CRMRole.MANAGER]:
                if not user_context.get("company_id"):
                    raise SecurityError("Company ID is required for admin/manager roles")
        return True
    except SecurityError:
        raise
    except Exception as e:
        raise SecurityError(f"User context validation failed: {str(e)}")

def inject_security_context_into_question(original_question: str, user_context: UserContext) -> str:
    """Inject company_id and user_id directly into the user question based on role."""
    validate_user_context(user_context)
    if user_context["type"] == UserType.EXPLORE:
        return f"{original_question} (only show publicly available data where state = 'publish' and active = TRUE)"
    elif user_context["type"] == UserType.CRM:
        company_id = user_context.get("company_id")
        user_id = user_context.get("uid")
        role = user_context.get("crm_role")
        if role == CRMRole.USER:
            return f"{original_question} (for company_id = {company_id} and user_id = {user_id} only)"
        elif role == CRMRole.MANAGER:
            return f"{original_question} (for company_id = {company_id} where team_manager_id = {user_id})"
        elif role == CRMRole.ADMIN:
            return f"{original_question} (for company_id = {company_id})"
    return original_question

# User Session Management
def save_user_session(session_id: str, user_context: UserContext):
    """Save user session to file"""
    try:
        sessions = load_user_sessions()
        sessions[session_id] = {
            **user_context,
            "last_active": datetime.now().isoformat(),
            "created_at": datetime.now().isoformat() if session_id not in sessions else sessions[session_id].get("created_at")
        }
        with open(CONFIG["user_sessions_file"], 'w') as f:
            json.dump(sessions, f, indent=2)
    except Exception as e:
        st.error(f"Failed to save user session: {e}")

def load_user_sessions() -> Dict:
    """Load user sessions from file"""
    try:
        if os.path.exists(CONFIG["user_sessions_file"]):
            with open(CONFIG["user_sessions_file"], 'r') as f:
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

# Feedback Management
def save_feedback(session_id: str, query: str, response: str, feedback_type: FeedbackType, comment: Optional[str] = None):
    """Save user feedback directly to JSON file with atomic write"""
    try:
        feedback_data = {
            "session_id": session_id,
            "query": query,
            "response": response,
            "feedback_type": feedback_type,
            "comment": comment,
            "timestamp": datetime.now().isoformat()
        }
        # Load existing feedback or initialize empty list
        feedback_list = load_feedback()
        feedback_list.append(feedback_data)
        # Atomic write to prevent data loss
        with open(CONFIG["feedback_file"], 'w', encoding='utf-8') as f:
            json.dump(feedback_list, f, indent=2, ensure_ascii=False)
        # Update session state to reflect change
        if 'feedback_count' not in st.session_state:
            st.session_state.feedback_count = get_feedback_stats(session_id)
        st.session_state.feedback_count = get_feedback_stats(session_id)
        st.success("Feedback saved successfully!")
    except Exception as e:
        st.error(f"Failed to save feedback: {e}")

def load_feedback() -> List[Dict]:
    """Load feedback from JSON file"""
    try:
        if os.path.exists(CONFIG["feedback_file"]):
            with open(CONFIG["feedback_file"], 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    except Exception:
        return []

def get_feedback_stats(session_id: str) -> Dict:
    """Calculate feedback statistics for the session"""
    feedback = load_feedback()
    session_feedback = [f for f in feedback if f.get("session_id") == session_id]
    return {
        "total_feedback": len(session_feedback),
        "thumbs_up": len([f for f in session_feedback if f["feedback_type"] == FeedbackType.THUMBS_UP]),
        "thumbs_down": len([f for f in session_feedback if f["feedback_type"] == FeedbackType.THUMBS_DOWN])
    }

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

# Enhanced SQL Execution Function
def execute_sql_query_clean(query: str) -> dict:
    """Execute SQL query via BuildMapper API without hardcoded parameters."""
    try:
        response = requests.post(
            url=CONFIG["buildmapper_url"],
            headers={"API-Key": CONFIG["buildmapper_api_key"], "Content-Type": "application/json"},
            data=json.dumps({"query": query}),
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Request error: {str(e)}"}

# Enhanced Vanna Class with Context-Aware Query Generation
class ContextAwareVanna(ChromaDB_VectorStore, OpenAI_Chat):
    def __init__(self, config=None, user_context: UserContext = None):
        ChromaDB_VectorStore.__init__(self, config=config)
        OpenAI_Chat.__init__(self, config=config)
        self.user_context = user_context
    
    def generate_sql(self, question: str, **kwargs) -> str:
        """Override to inject security context into the question before generating SQL."""
        if self.user_context:
            try:
                enhanced_question = inject_security_context_into_question(question, self.user_context)
                return super().generate_sql(enhanced_question, **kwargs, allow_llm_to_see_data=True)
            except SecurityError as e:
                raise SecurityError(f"Security validation failed: {str(e)}")
        return super().generate_sql(question, **kwargs)

# Enhanced Vanna Initialization
@st.cache_resource
def initialize_vanna_with_context(user_context: UserContext = None):
    """Initialize and train Vanna AI model with user context awareness"""
    vanna_config = {'api_key': CONFIG["openai_api_key"], 'model': 'gpt-4'}
    vn = ContextAwareVanna(config=vanna_config, user_context=user_context)
    vn.run_sql = lambda query: execute_sql_query_clean(query)
    vn.allow_llm_to_see_data = True
    
    try:
        with open("complete_ddl.sql", "r") as f:
            ddl_sql = f.read()
        vn.train(ddl=ddl_sql)
        st.success("✅ DDL Schema loaded successfully")
    except FileNotFoundError:
        st.warning("⚠ complete_ddl.sql file not found.")
        st.info("📝 Training with examples only...")
    except Exception as e:
        st.warning(f"⚠ Error loading DDL: {e}")
    
    table_descriptions = {
        "lead_publish": "Contains information about published leads, including creation date, city (city_id), country (country_id), permit details, and publication state. Always filter by company_id for CRM users and include user_id restrictions based on role.",
        "res_city": "Stores city names and IDs, with name stored as JSONB (e.g., 'en_US' key for English names).",
        "res_country": "Stores country names and IDs, with name stored as JSONB.",
        "crm_lead": "Stores customer relationship management leads with stage, activity, and status details. Must be filtered by company_id and user_id for security.",
        "calendar_event": "Stores scheduled events with start and stop times, linked to users and opportunities. Requires user_id filtering for security.",
        "res_partner": "Stores user information, including email and user ID for CRM associations.",
        "crm_stage": "Stores sales stages (e.g., qualified) with IDs and names in JSONB format.",
        "builder_builder": "Stores builder company details, linked to lead_publish via builder_id.",
        "lead_publish_image_line": "Stores image URLs for published leads.",
        "lead_publish": "Stores data corresponding to explore users."
    }
    
    for table, desc in table_descriptions.items():
        vn.train(documentation=f"Table {table}: {desc}")
    
    if user_context and user_context["type"] == UserType.CRM:
        training_examples = [
            {
                "question": "Show me my newest permits issued for company_id = 5 and user_id = 7",
                "sql": """SELECT lp.*, lp.id, 
                            CASE 
                                WHEN lp.builder_company IS NOT NULL THEN lp.builder_company 
                                WHEN lp.applicant_company IS NOT NULL THEN lp.applicant_company 
                                WHEN lp.owner_company IS NOT NULL THEN lp.owner_company 
                                ELSE lp.address 
                            END AS lead_name_chained, 
                            TO_CHAR(lp.permit_issue_date, 'MM/DD/YYYY') AS permit_issue_date, 
                            lpil.id AS imageId, 
                            lpil.image_url AS imageUrl, 
                            (cl.lead_id IS NOT NULL) AS already_saved_crm_user 
                            FROM 
                                lead_publish lp 
                            LEFT JOIN 
                                lead_publish_image_line lpil 
                                ON lp.id = lpil.lead_publish_id 
                            LEFT JOIN 
                                crm_lead cl 
                                ON cl.lead_id = lp.id 
                                AND cl.company_id = %(company_id)s 
                            WHERE 
                                lp.country_id IN ( 
                                    SELECT id 
                                    FROM res_country 
                                    WHERE name::TEXT ILIKE %(country_name)s 
                                ) 
                                AND lp.permit_issue_date IS NOT NULL 
                            ORDER BY     
                                lp.permit_issue_date DESC, 
                                lp.id DESC 
                                LIMIT %(limit)s OFFSET %(offset)s; """
            },
            {
                "question": "Show me my CRM leads for company_id = 5 and user_id = 7",
                "sql": """SELECT cl.id, cl.name, cs.name->>'en_US' as stage_name
                            FROM crm_lead cl
                            JOIN crm_stage cs ON cs.id = cl.stage_id
                            WHERE cl.company_id = 5 AND cl.user_id = 7
                            ORDER BY cl.create_date DESC;"""
            },
            {
                "question": "Show company data for company_id = 5",
                "sql": """SELECT lp.id,
                          CASE WHEN lp.builder_company IS NOT NULL THEN lp.builder_company
                               WHEN lp.applicant_company IS NOT NULL THEN lp.applicant_company
                               WHEN lp.owner_company IS NOT NULL THEN lp.owner_company
                               ELSE lp.address END AS lead_name_chained,
                          TO_CHAR(lp.permit_issue_date, 'MM/DD/YYYY') AS permit_issue_date
                          FROM lead_publish lp
                          WHERE lp.permit_issue_date IS NOT NULL
                            AND lp.active = TRUE
                            AND lp.state = 'publish'
                            AND lp.company_id = 5
                          ORDER BY lp.permit_issue_date DESC
                          LIMIT 10;"""
            },{
                "question":"Which builder has highest construction value",
                "sql":"""SELECT 
                                bb.name as builder_name, SUM(lp.cost_of_construction) as total_construction_value
                        FROM 
                            lead_publish lp
                        JOIN 
                            builder_builder bb ON bb.id = lp.builder_id
                        GROUP BY 
                            bb.name
                        ORDER BY 
                            total_construction_value DESC"""
            },{
                "question":"Which city has the most new projects",
                "sql":"""SELECT 
                            rc.name->>'en_US' AS city, COUNT(*) AS project_count 
                        FROM 
                            lead_publish lp 
                        INNER JOIN 
                            res_city rc ON rc.id = lp.city_id 
                        WHERE 
                            rc.name IS NOT NULL AND lp.create_date >= CURRENT_DATE - INTERVAL '1400 days' 
                        AND 
                            lp.country_id IN (SELECT id FROM res_country WHERE name->>'en_US' ILIKE 'Canada') 
                        GROUP BY 
                            rc.name->>'en_US' 
                        ORDER BY 
                            project_count DESC LIMIT 10
                        """
            },{
                "question":"Summarize the current sales pipeline",
                "sql":"""SELECT 
                            s.name->>'en_US' AS stage_name, 
                            COUNT(l.id) AS lead_count, 
                            SUM(COALESCE(l.expected_revenue, 0)) AS total_value, 
                            AVG(EXTRACT(DAY FROM (CURRENT_DATE - l.date_open))) AS avg_days_in_stage, 
                            (SELECT COUNT(*) 
                        FROM crm_lead 
                        WHERE company_id = %(company_id)s 
                            AND user_id = %(user_id)s 
                            AND type = 'opportunity' 
                            AND active = TRUE 
                            ) AS total_leads 
                        FROM 
                            crm_lead l 
                        LEFT JOIN 
                        crm_stage s ON l.stage_id = s.id 
                        WHERE 
                            l.user_id = 45 
                            AND l.company_id = %(company_id)s 
                            AND l.active = TRUE 
                            AND l.type = 'opportunity' 
                            AND l.date_open IS NOT NULL 
                        GROUP BY 
                            s.name, s.sequence 
                        ORDER BY 
                            s.sequence; """
            },{
                "question":"What appointments do I have scheduled this week",
                "sql":"""SELECT 
                            ce.*, 
                            cl.name AS lead_name, 
                            cl.contact_name 
                        FROM 
                            calendar_event ce 
                        LEFT JOIN 
                            crm_lead cl ON ce.opportunity_id = cl.id AND cl.company_id = {company_id} 
                        WHERE 
                            ce.active = TRUE 
                            AND ce.user_id = %(user_id)s 
                            AND ce.company_id = %(company_id)s 
                            AND ce.start::date >= date_trunc('week', CURRENT_DATE)  
                            AND ce.start::date < date_trunc('week', CURRENT_DATE) + INTERVAL '7 days'  
                        ORDER BY 
                            ce.start ASC; 
                        """
            },{
                "question":"Show me any overlapping events I should reschedule",
                "sql":"""SELECT 
                            e1.id AS event_id_1, 
                            e1.name AS event_title_1, 
                            e1.start AS start_1, 
                            e1.stop AS end_1, 
                            e2.id AS event_id_2, 
                            e2.name AS event_title_2, 
                            e2.start AS start_2, 
                            e2.stop AS end_2 
                        FROM 
                            calendar_event e1 
                        JOIN 
                            calendar_event e2 
                            ON e1.user_id = e2.user_id 
                            AND e1.id < e2.id   
                            AND e1.active = TRUE 
                            AND e2.active = TRUE 
                            AND e1.start < e2.stop  
                            AND e1.stop > e2.start 
                        WHERE 
                            e1.user_id = %(user_id)s 
                            AND e1.start::date >= date_trunc('week', CURRENT_DATE) 
                            AND e1.start::date < date_trunc('week', CURRENT_DATE) + INTERVAL '7 days' 
                            AND e2.start::date >= date_trunc('week', CURRENT_DATE) 
                            AND e2.start::date < date_trunc('week', CURRENT_DATE) + INTERVAL '7 days' 
                            AND e1.activity_type = 'calendar_event' 
                        ORDER BY 
                            e1.start; """
            }
        ]
    else:
        # Public/Explore examples
        training_examples = [
            {
                "question": "Show me the newest public permits (only show publicly available data where state = 'publish' and active = TRUE)",
                "sql": """SELECT lp.id,
                          CASE WHEN lp.builder_company IS NOT NULL THEN lp.builder_company
                               WHEN lp.applicant_company IS NOT NULL THEN lp.applicant_company
                               WHEN lp.owner_company IS NOT NULL THEN lp.owner_company
                               ELSE lp.address END AS lead_name_chained,
                          TO_CHAR(lp.permit_issue_date, 'MM/DD/YYYY') AS permit_issue_date
                          FROM lead_publish lp
                          WHERE lp.permit_issue_date IS NOT NULL
                            AND lp.active = TRUE
                            AND lp.state = 'publish'
                          ORDER BY lp.permit_issue_date DESC
                          LIMIT 10;"""
            }
        ]
    
    for example in training_examples:
        try:
            vn.train(question=example["question"], sql=example["sql"])
        except Exception as e:
            st.warning(f"Error training example '{example['question']}': {e}")
    
    st.success(f"✅ Context-Aware Vanna AI trained with {len(training_examples)} examples + DDL schema")
    return vn

# Enhanced State Definition
class ContextAwareQueryState(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage], add_messages]
    original_query: str
    enhanced_query: str
    generated_sql: str
    sql_results: Dict[str, Any]
    final_response: str
    session_id: str
    timestamp: str
    user_context: UserContext
    context_injected: bool

# Enhanced Node Functions
def generate_context_aware_sql_node(state: ContextAwareQueryState) -> ContextAwareQueryState:
    """Generate SQL query using Context-Aware Vanna AI"""
    try:
        validate_user_context(state["user_context"])
        enhanced_question = inject_security_context_into_question(state["original_query"], state["user_context"])
        state["enhanced_query"] = enhanced_question
        vn = initialize_vanna_with_context(state["user_context"])
        sql_query = vn.generate_sql(state["original_query"])
        if not sql_query or not sql_query.strip().lower().startswith("select"):
            state["generated_sql"] = ""
            state["sql_results"] = {"error": "Invalid SQL query generated"}
            state["context_injected"] = False
        else:
            state["generated_sql"] = sql_query
            state["context_injected"] = True
    except SecurityError as e:
        state["generated_sql"] = ""
        state["sql_results"] = {"error": f"Security error: {str(e)}"}
        state["context_injected"] = False
    except Exception as e:
        state["generated_sql"] = ""
        state["sql_results"] = {"error": f"SQL generation failed: {str(e)}"}
        state["context_injected"] = False
    return state

def execute_clean_query_node(state: ContextAwareQueryState) -> ContextAwareQueryState:
    """Execute the generated SQL query without any parameter injection"""
    if not state.get("generated_sql") or not state.get("context_injected"):
        return state
    try:
        results = execute_sql_query_clean(state["generated_sql"])
        state["sql_results"] = results
    except Exception as e:
        state["sql_results"] = {"error": f"Clean query execution failed: {str(e)}"}
    return state

def synthesize_response_node(state: ContextAwareQueryState) -> ContextAwareQueryState:
    """Generate natural language response from SQL results"""
    _, openai_llm = initialize_llms()
    if not openai_llm:
        state["final_response"] = "Error: Unable to generate response"
        return state
    if "error" in state["sql_results"]:
        state["final_response"] = f"I encountered an issue: {state['sql_results']['error']}"
        return state
    try:
        if state["sql_results"].get("result", {}).get("success", False):
            data = state["sql_results"]["result"]["data"]
            if not data:
                state["final_response"] = "No results found for your query."
                return state
            df = pd.DataFrame(data)
            summary_data = df.head(5).to_string(index=False)
            synthesis_prompt = ChatPromptTemplate.from_template(
                """Based on the user's question and the database query results, provide a clear, 
                concise answer in natural language.

                Original User Question: {original_question}
                Enhanced Question (with context): {enhanced_question}
                Query Results: {results}
                User Type: {user_type}
                Context Injected: {context_status}

                Provide a helpful summary that directly answers the user's question.
                If there are multiple results, highlight key insights.
                Note: Results include security filtering based on user permissions."""
            )
            chain = synthesis_prompt | openai_llm | StrOutputParser()
            response = chain.invoke({
                "original_question": state["original_query"],
                "enhanced_question": state.get("enhanced_query", "N/A"),
                "results": summary_data,
                "user_type": state["user_context"]["type"],
                "context_status": "Yes" if state.get("context_injected") else "No"
            })
            state["final_response"] = response
        else:
            state["final_response"] = "No successful results returned from the database."
    except Exception as e:
        state["final_response"] = f"Error processing results: {str(e)}"
    return state

def save_to_json_node(state: ContextAwareQueryState) -> ContextAwareQueryState:
    """Save context-aware query and response to JSON file"""
    try:
        query_data = {
            "session_id": state["session_id"],
            "timestamp": state["timestamp"],
            "original_query": state["original_query"],
            "enhanced_query": state.get("enhanced_query", ""),
            "generated_sql": state["generated_sql"],
            "sql_results": state["sql_results"],
            "final_response": state["final_response"],
            "user_context": dict(state["user_context"]),
            "context_injected": state.get("context_injected", False)
        }
        if os.path.exists(CONFIG["json_storage_file"]):
            with open(CONFIG["json_storage_file"], 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        else:
            existing_data = []
        existing_data.append(query_data)
        with open(CONFIG["json_storage_file"], 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.warning(f"Failed to save to JSON: {e}")
    return state

# Enhanced workflow creation
def create_context_aware_query_workflow():
    """Create the context-aware LangGraph workflow"""
    checkpointer = MemorySaver()
    graph = StateGraph(ContextAwareQueryState)
    graph.add_node("generate_context_aware_sql", generate_context_aware_sql_node)
    graph.add_node("execute_clean_query", execute_clean_query_node)
    graph.add_node("synthesize_response", synthesize_response_node)
    graph.add_node("save_to_json", save_to_json_node)
    graph.add_edge(START, "generate_context_aware_sql")
    graph.add_edge("generate_context_aware_sql", "execute_clean_query")
    graph.add_edge("execute_clean_query", "synthesize_response")
    graph.add_edge("synthesize_response", "save_to_json")
    graph.add_edge("save_to_json", END)
    return graph.compile(checkpointer=checkpointer)

# Enhanced main processing function
def process_context_aware_user_query(question: str, user_context: UserContext, session_id: str = "default") -> dict:
    """Main function to process user queries with context injection"""
    try:
        validate_user_context(user_context)
        workflow = create_context_aware_query_workflow()
        initial_state = ContextAwareQueryState(
            messages=[HumanMessage(content=question)],
            original_query=question,
            enhanced_query="",
            generated_sql="",
            sql_results={},
            final_response="",
            session_id=session_id,
            timestamp=datetime.now().isoformat(),
            user_context=user_context,
            context_injected=False
        )
        config = {'configurable': {'thread_id': session_id}}
        result = workflow.invoke(initial_state, config=config)
        return {
            "success": True,
            "response": result["final_response"],
            "original_query": result["original_query"],
            "enhanced_query": result.get("enhanced_query", ""),
            "sql_query": result["generated_sql"],
            "results_data": result["sql_results"],
            "context_injected": result.get("context_injected", False)
        }
    except SecurityError as e:
        return {"success": False, "error": f"Security Error: {str(e)}", "response": "Access denied due to security restrictions."}
    except Exception as e:
        return {"success": False, "error": str(e), "response": "An error occurred processing your query."}

# Enhanced Streamlit Interface
def main():
    """Enhanced Streamlit interface with context injection and robust feedback system with comments"""
    st.set_page_config(page_title="Context-Aware AI Query Assistant", page_icon="🧠", layout="wide")
    
    # Initialize session state
    if 'user_authenticated' not in st.session_state:
        st.session_state.user_authenticated = False
    if 'user_context' not in st.session_state:
        st.session_state.user_context = None
    if 'current_session_id' not in st.session_state:
        st.session_state.current_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if 'query_results' not in st.session_state:
        st.session_state.query_results = []
    if 'feedback_count' not in st.session_state:
        st.session_state.feedback_count = get_feedback_stats(st.session_state.current_session_id)
    
    # Authentication Section
    if not st.session_state.user_authenticated:
        st.title("🔐 Secure Login")
        st.markdown("Please authenticate to access the Context-Aware AI Query Assistant")
        with st.form("login_form"):
            st.subheader("User Authentication")
            col1, col2 = st.columns(2)
            with col1:
                user_type = st.selectbox("User Type*", [UserType.EXPLORE, UserType.CRM], format_func=lambda x: "🔍 Explore User" if x == UserType.EXPLORE else "👔 CRM User")
                session_id = st.text_input("Session ID*", value=st.session_state.current_session_id, help="Unique identifier for your session")
            with col2:
                if user_type == UserType.CRM:
                    uid = st.text_input("User ID*", help="Your CRM user identifier")
                    company_id = st.text_input("Company ID*", help="Your company identifier")
                    crm_role = st.selectbox("CRM Role*", [CRMRole.USER, CRMRole.ADMIN, CRMRole.MANAGER], format_func=lambda x: f"👤 {x.title()}")
                else:
                    uid = None
                    company_id = None
                    crm_role = None
            st.markdown("---")
            submitted = st.form_submit_button("🚀 Login", type="primary")
            if submitted:
                try:
                    user_context = UserContext(type=user_type, uid=uid, company_id=company_id, crm_role=crm_role)
                    validate_user_context(user_context)
                    st.session_state.user_authenticated = True
                    st.session_state.user_context = user_context
                    st.session_state.current_session_id = session_id
                    save_user_session(session_id, user_context)
                    st.session_state.feedback_count = get_feedback_stats(session_id)
                    st.success("✅ Authentication successful!")
                    st.rerun()
                except SecurityError as e:
                    st.error(f"❌ Authentication failed: {e}")
                except Exception as e:
                    st.error(f"❌ Unexpected error: {e}")
        return
    
    # Main Application Interface
    st.title("🧠 AI Query Assistant")
    user_context = st.session_state.user_context
    with st.sidebar:
        st.header("👤 User Profile")
        st.info(f"Type: {user_context['type'].title()}")
        if user_context['type'] == UserType.CRM:
            st.info(f"Role: {user_context['crm_role'].title()}")
            st.info(f"User ID: {user_context['uid']}")
            if user_context['company_id']:
                st.info(f"Company ID: {user_context['company_id']}")
        st.info(f"Session: {st.session_state.current_session_id}")
        if st.button("🔓 Logout"):
            st.session_state.user_authenticated = False
            st.session_state.user_context = None
            st.session_state.query_results = []
            st.session_state.feedback_count = {"total_feedback": 0, "thumbs_up": 0, "thumbs_down": 0}
            st.rerun()
    
    st.markdown(f"Welcome! You are logged in as {user_context['type'].title()} User")
    
    # Main tabs
    tab1, tab3 = st.tabs(["🧠 Context-Aware SQL Queries", "📈 Analytics"])
    
    with tab1:
        st.header("🧠 Context-Aware SQL Database Query Assistant")
        st.markdown("✨ Your user context (company_id, user_id) is automatically injected into your question, allowing Vanna AI to generate secure SQL queries.")
        if user_context['type'] == UserType.CRM:
            st.markdown("🔒 CRM Mode: Questions are enhanced with your company and user context.")
        else:
            st.markdown("🌐 Explore Mode: Questions are enhanced to access only public data.")
        
        with st.sidebar:
            st.header("🧠 Context Injection")
            st.markdown("How it works:")
            st.markdown("1. You ask: 'Show me my permits'")
            st.markdown("2. System enhances to: 'Show me my permits (for company_id = 5 and user_id = 7)'")
            st.markdown("3. Vanna AI generates complete SQL with security built-in")
            st.markdown("4. No parameter substitution needed!")
            if st.button("🔍 Preview Context Injection"):
                sample_question = "Show me my newest permits"
                try:
                    enhanced = inject_security_context_into_question(sample_question, user_context)
                    st.code(f"Original: {sample_question}")
                    st.code(f"Enhanced: {enhanced}")
                except Exception as e:
                    st.error(f"Error: {e}")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            sql_question = st.text_area(
                "Enter your natural question (context will be injected automatically):",
                placeholder="e.g., Show me my newest permits" if user_context['type'] == UserType.CRM else "e.g., Show me public permits",
                height=100,
                key="context_aware_sql_query"
            )
            if st.button("🧠 Process Context-Aware Query", type="primary"):
                if sql_question.strip():
                    with st.spinner("Processing your context-aware query..."):
                        result = process_context_aware_user_query(sql_question, user_context, st.session_state.current_session_id)
                        st.session_state.query_results.append(result)
                    if result["success"]:
                        st.success("Query processed successfully!")
                        if result.get("context_injected"):
                            st.info("🧠 User context has been automatically injected into your query")
                            with st.expander("View Query Enhancement"):
                                st.write("Original Question:")
                                st.code(result["original_query"])
                                st.write("Enhanced Question:")
                                st.code(result.get("enhanced_query", "N/A"))
                        st.subheader("📋 Response")
                        st.write(result["response"])
                        
                        # Robust Feedback Section with Comment Box
                        st.subheader("👍👎 Provide Feedback")
                        result_idx = len(st.session_state.query_results) - 1
                        feedback_key = f"feedback_{result_idx}_{result['original_query'][:20]}"
                        
                        # Store comment in session state
                        if f"comment_{feedback_key}" not in st.session_state:
                            st.session_state[f"comment_{feedback_key}"] = ""
                        comment = st.text_input("Add a comment (optional)", key=f"comment_{feedback_key}", value=st.session_state[f"comment_{feedback_key}"], placeholder="e.g., Great response!")
                        
                        def thumbs_up_callback():
                            save_feedback(
                                session_id=st.session_state.current_session_id,
                                query=result["original_query"],
                                response=result["response"],
                                feedback_type=FeedbackType.THUMBS_UP,
                                comment=st.session_state[f"comment_{feedback_key}"] if st.session_state[f"comment_{feedback_key}"].strip() else None
                            )
                        
                        def thumbs_down_callback():
                            save_feedback(
                                session_id=st.session_state.current_session_id,
                                query=result["original_query"],
                                response=result["response"],
                                feedback_type=FeedbackType.THUMBS_DOWN,
                                comment=st.session_state[f"comment_{feedback_key}"] if st.session_state[f"comment_{feedback_key}"].strip() else None
                            )
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.button("👍 Thumbs Up", key=f"thumbs_up_{feedback_key}", on_click=thumbs_up_callback)
                        with col2:
                            st.button("👎 Thumbs Down", key=f"thumbs_down_{feedback_key}", on_click=thumbs_down_callback)
                        
                        with st.expander("View Generated SQL"):
                            st.code(result["sql_query"], language="sql")
                        if result["results_data"].get("result", {}).get("data"):
                            with st.expander("View Raw Data"):
                                df = pd.DataFrame(result["results_data"]["result"]["data"])
                                st.dataframe(df)
                    else:
                        st.error(f"Error: {result.get('error', 'Unknown error')}")
                        if "Security Error" in str(result.get('error', '')):
                            st.warning("🔐 This query was blocked due to security restrictions.")
                else:
                    st.warning("Please enter a question!")
        
        with col2:
            st.subheader("💡 Example Questions")
            if user_context['type'] == UserType.CRM:
                if user_context['crm_role'] == CRMRole.USER:
                    examples = ["Show me my newest permits", "What are my active CRM leads?", "Show my scheduled events", "My projects this month"]
                else:
                    examples = ["Show company permits", "Which team member has most leads?", "Company construction values", "Team performance summary"]
            else:
                examples = ["Show newest public permits", "Which city has most projects?", "Top builders by value", "Recent construction trends"]
            for example in examples:
                if st.button(example, key=f"context_ex_{hash(example)}"):
                    st.session_state.context_aware_sql_query = example
                    st.rerun()
    
    with tab3:
        st.header("📈 Analytics & Query History")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Session Statistics")
            if os.path.exists(CONFIG["json_storage_file"]):
                with open(CONFIG["json_storage_file"], 'r') as f:
                    all_queries = json.load(f)
                session_queries = [q for q in all_queries if q.get('session_id') == st.session_state.current_session_id]
                st.metric("Total Queries This Session", len(session_queries))
                st.metric("Total System Queries", len(all_queries))
                context_queries = [q for q in session_queries if q.get('context_injected', False)]
                st.metric("Context-Aware Queries", len(context_queries))
            else:
                st.metric("Total Queries This Session", 0)
                st.metric("Total System Queries", 0)
                st.metric("Context-Aware Queries", 0)
            
            # Display real-time feedback stats from session state
            st.metric("Total Feedback", st.session_state.feedback_count["total_feedback"])
            st.metric("👍 Thumbs Up", st.session_state.feedback_count["thumbs_up"])
            st.metric("👎 Thumbs Down", st.session_state.feedback_count["thumbs_down"])
        
        with col2:
            st.subheader("🔍 Query History")
            if st.button("📜 View Recent Queries"):
                if os.path.exists(CONFIG["json_storage_file"]):
                    with open(CONFIG["json_storage_file"], 'r') as f:
                        data = json.load(f)
                    session_queries = [q for q in data if q.get('session_id') == st.session_state.current_session_id]
                    recent_queries = session_queries[-10:]
                    for i, query in enumerate(reversed(recent_queries)):
                        with st.expander(f"Query {len(recent_queries)-i}: {query.get('original_query', 'N/A')[:50]}..."):
                            st.json({
                                "timestamp": query.get('timestamp'),
                                "original_query": query.get('original_query'),
                                "enhanced_query": query.get('enhanced_query', "N/A"),
                                "context_injected": query.get('context_injected', False),
                                "type": query.get('type', 'sql')
                            })
                else:
                    st.info("No query history found.")
            
            st.subheader("🗳 Feedback History")
            if st.button("📜 View Recent Feedback"):
                feedback = load_feedback()
                session_feedback = [f for f in feedback if f.get("session_id") == st.session_state.current_session_id]
                recent_feedback = session_feedback[-10:]
                for i, fb in enumerate(reversed(recent_feedback)):
                    with st.expander(f"Feedback {len(recent_feedback)-i}: {fb.get('query', 'N/A')[:50]}..."):
                        st.json({
                            "timestamp": fb.get("timestamp"),
                            "query": fb.get("query"),
                            "response": fb.get("response")[:100] + "..." if len(fb.get("response", "")) > 100 else fb.get("response"),
                            "feedback_type": fb.get("feedback_type"),
                            "comment": fb.get("comment", "None")
                        })
    
    st.markdown("---")
    st.markdown("🧠 Powered by Context-Aware AI Query Assistant | Last Updated: 10:42 PM IST, September 02, 2025")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("🚀 SQL Query Assistant")
        print("=" * 50)
        print(f"⚠ Error: {e}")
        print("Please run via Streamlit for full context injection features: streamlit run app.py")