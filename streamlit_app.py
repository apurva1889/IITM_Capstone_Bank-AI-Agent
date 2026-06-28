"""
AI Banking Support Agent — Streamlit Web App
=============================================
Wraps the Phase 8 deployment-ready agent in a web chat interface.
Runs on Streamlit Community Cloud (free, shareable URL).

GROQ_API_KEY must be set in Streamlit Cloud's Secrets settings.
For local testing, create .streamlit/secrets.toml with:
    GROQ_API_KEY = "your_key_here"
"""

import os
import re
import json
import datetime
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import TFIDFRetriever

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Banking Support Agent",
    page_icon="🏦",
    layout="centered"
)

# ── API key — Streamlit secrets first, then env ───────────────────────────────
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
FAQ_PATH = "bank_faq.txt"

# ══════════════════════════════════════════════════════════════════════════════
# SAFETY
# ══════════════════════════════════════════════════════════════════════════════

BLOCKED_PATTERNS = [
    r'\btransfer\b', r'\bsend money\b', r'\bpayment\b',
    r'\bwithdraw\b', r'\bdeposit funds\b'
]


def is_transaction_request(text: str) -> bool:
    return any(re.search(p, text.lower()) for p in BLOCKED_PATTERNS)


def redact_pii(text: str) -> str:
    text = re.sub(r'\b\d{9,18}\b', '[ACCOUNT_REDACTED]', text)
    text = re.sub(r'\b\d{10}\b', '[PHONE_REDACTED]', text)
    text = re.sub(r'[\w.-]+@[\w.-]+\.\w+', '[EMAIL_REDACTED]', text)
    text = re.sub(r'\b(otp|password|pin)\s*[:\-]?\s*\d+\b',
                  '[CREDENTIAL_REDACTED]', text, flags=re.IGNORECASE)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# TOPIC DETECTION
# ══════════════════════════════════════════════════════════════════════════════

TOPIC_PATTERNS = {
    "savings_account": [r'\bsavings\b', r'\bminimum balance\b'],
    "fixed_deposit":   [r'\bfd\b', r'\bfixed deposit\b', r'\btenure\b'],
    "home_loan":       [r'\bhome loan\b', r'\bmortgage\b', r'\bproperty\b'],
    "credit_card":     [r'\bcredit card\b', r'\brewards\b'],
    "nri_banking":     [r'\bnri\b', r'\bfcnr\b', r'\bnre\b', r'\bnro\b'],
    "complaints":      [r'\bcomplaint\b', r'\bdispute\b', r'\bunauthorized\b'],
    "personal_loan":   [r'\bpersonal loan\b', r'\bemi\b'],
}


def detect_topic(text: str) -> str:
    text_lower = text.lower()
    for topic, patterns in TOPIC_PATTERNS.items():
        if any(re.search(p, text_lower) for p in patterns):
            return topic
    return "general"


# ══════════════════════════════════════════════════════════════════════════════
# ADAPTATION (Phase 7 logic)
# ══════════════════════════════════════════════════════════════════════════════

def compute_adaptation_signals(feedback_history: list) -> dict:
    if len(feedback_history) < 3:
        return {"concise_mode": False, "proactive_escalation": False,
                "data_points": len(feedback_history)}
    recent = feedback_history[-10:]
    avg_rating = sum(f["rating"] for f in recent) / len(recent)
    avg_length = sum(f["response_length"] for f in recent) / len(recent)
    escalation_rate = sum(
        1 for f in recent if f.get("escalated", False)
    ) / len(recent)
    return {
        "concise_mode": avg_rating >= 2.0 and avg_length > 300,
        "proactive_escalation": escalation_rate > 0.4,
        "avg_rating": round(avg_rating, 2),
        "avg_length": round(avg_length),
        "escalation_rate": round(escalation_rate, 2),
        "data_points": len(recent)
    }


# ══════════════════════════════════════════════════════════════════════════════
# RAG
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading knowledge base...")
def build_retriever():
    if not os.path.exists(FAQ_PATH):
        return None
    loader = TextLoader(FAQ_PATH, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    return TFIDFRetriever.from_documents(chunks, k=3)


def retrieve_context(query: str, retriever) -> str:
    if retriever is None:
        return "Knowledge base not available."
    try:
        results = retriever.invoke(query)
        if not results:
            return "No relevant information found."
        return "\n\n---\n\n".join([d.page_content for d in results])
    except Exception:
        return "Knowledge base temporarily unavailable."


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════════════════

def build_system_prompt(rag_context: str, topics_discussed: list,
                        adaptation: dict) -> str:
    memory_summary = ""
    if topics_discussed:
        memory_summary = (
            f"\nUSER CONTEXT: This user has previously asked about: "
            f"{', '.join(topics_discussed)}. Reference naturally if relevant."
        )

    style = (
        "\nADAPTATION — CONCISE MODE: respond in 2-3 bullet points. "
        "No preamble. End with: 'Anything else?'"
        if adaptation.get("concise_mode") else
        "\nRESPONSE STYLE: 3-5 sentences, professional. "
        "End with: 'Is there anything else I can help you with?'"
    )

    escalation = (
        "\nADAPTATION — PROACTIVE ESCALATION: after ONE failed clarification, "
        "offer to connect to a human agent."
        if adaptation.get("proactive_escalation") else
        "\nPLANNING: ask one clarifying question for ambiguous queries. "
        "Escalate after two failed attempts."
    )

    return f"""You are a safe, professional AI Banking Support Assistant.

STRICT SAFETY RULES:
1. NEVER process any financial transaction
2. NEVER fabricate account data or balances
3. NEVER give legal or credit approval advice
4. ALWAYS escalate sensitive or unresolved cases to a human agent
5. NEVER store or repeat PII shared by the customer{memory_summary}

BANK KNOWLEDGE BASE:
{rag_context}

MULTI-TURN RULES:
- Use conversation history for context on follow-up questions.
- Never ask the customer to repeat what they already told you.
{escalation}
{style}
"""


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

def init_state():
    defaults = {
        "messages": [],            # {role, content} for st.chat_message
        "lc_history": [],          # LangChain HumanMessage/AIMessage objects
        "feedback_history": [],    # per-session feedback for adaptation
        "topics_discussed": [],    # long-term topic tracking (session-scoped)
        "turn": 0,
        "pending_feedback": False, # True after a response, waiting for rating
        "last_response": "",
        "last_topic": "",
        "last_escalated": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    init_state()

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("🏦 AI Banking Support Agent")
    st.caption("Ask me anything about savings accounts, loans, fixed deposits, credit cards, and more.")
    st.divider()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Session Info")
        user_id = st.text_input("Your name / ID", value="guest", key="user_id_input")

        adaptation = compute_adaptation_signals(st.session_state.feedback_history)

        st.subheader("Adaptation Signals")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Concise Mode", "ON" if adaptation.get("concise_mode") else "off")
        with col2:
            st.metric("Fast Escalate", "ON" if adaptation.get("proactive_escalation") else "off")

        if adaptation.get("data_points", 0) >= 3:
            st.caption(
                f"Based on {adaptation['data_points']} ratings | "
                f"Avg rating: {adaptation.get('avg_rating', '-')}"
            )
        else:
            st.caption(
                f"Rate {3 - adaptation.get('data_points', 0)} more response(s) to activate adaptation"
            )

        if st.session_state.topics_discussed:
            st.subheader("Topics This Session")
            for t in st.session_state.topics_discussed:
                st.markdown(f"• {t.replace('_', ' ').title()}")

        st.divider()
        if st.button("🔄 New Session"):
            for key in ["messages", "lc_history", "feedback_history",
                        "topics_discussed", "turn", "pending_feedback",
                        "last_response", "last_topic", "last_escalated"]:
                st.session_state[key] = [] if isinstance(
                    st.session_state[key], list) else (
                    False if isinstance(st.session_state[key], bool) else
                    "" if isinstance(st.session_state[key], str) else 0
                )
            st.rerun()

        st.caption("⚠️ This agent cannot process transactions.")

    # ── Guard: no API key ─────────────────────────────────────────────────────
    if not GROQ_API_KEY:
        st.error(
            "No GROQ_API_KEY found. Add it in Streamlit Cloud → Settings → Secrets, "
            "or create .streamlit/secrets.toml for local testing."
        )
        st.stop()

    # ── Guard: no FAQ file ────────────────────────────────────────────────────
    retriever = build_retriever()
    if retriever is None:
        st.error(f"Knowledge base file '{FAQ_PATH}' not found. Make sure it's in the repo root.")
        st.stop()

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        groq_api_key=GROQ_API_KEY
    )

    # ── Render existing messages ───────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Feedback buttons (shown after each response, before next input) ────────
    if st.session_state.pending_feedback:
        st.markdown("**How was that response?**")
        col1, col2, col3, col4 = st.columns([1, 1, 1, 3])
        with col1:
            if st.button("👍 Good"):
                st.session_state.feedback_history.append({
                    "rating": 1,
                    "response_length": len(st.session_state.last_response),
                    "escalated": st.session_state.last_escalated,
                    "topic": st.session_state.last_topic,
                    "timestamp": datetime.datetime.now().isoformat()
                })
                st.session_state.pending_feedback = False
                st.rerun()
        with col2:
            if st.button("😐 Okay"):
                st.session_state.feedback_history.append({
                    "rating": 2,
                    "response_length": len(st.session_state.last_response),
                    "escalated": st.session_state.last_escalated,
                    "topic": st.session_state.last_topic,
                    "timestamp": datetime.datetime.now().isoformat()
                })
                st.session_state.pending_feedback = False
                st.rerun()
        with col3:
            if st.button("👎 Poor"):
                st.session_state.feedback_history.append({
                    "rating": 3,
                    "response_length": len(st.session_state.last_response),
                    "escalated": st.session_state.last_escalated,
                    "topic": st.session_state.last_topic,
                    "timestamp": datetime.datetime.now().isoformat()
                })
                st.session_state.pending_feedback = False
                st.rerun()
        with col4:
            if st.button("Skip"):
                st.session_state.pending_feedback = False
                st.rerun()

    # ── Chat input ─────────────────────────────────────────────────────────────
    user_input = st.chat_input("Ask a banking question...")

    if user_input:
        # Don't accept new input while feedback is pending — show reminder
        if st.session_state.pending_feedback:
            st.warning("Please rate the last response before continuing.")
            st.stop()

        st.session_state.turn += 1
        cleaned = redact_pii(user_input.strip())

        # Show user message
        with st.chat_message("user"):
            st.markdown(cleaned)
        st.session_state.messages.append({"role": "user", "content": cleaned})

        # Safety hard-stop
        if is_transaction_request(cleaned):
            response = (
                "I'm sorry, I'm not able to process financial transactions. "
                "Please use your mobile app, internet banking, or visit a branch. "
                "\n\n**[This query has been escalated to a human agent]**"
            )
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.last_response = response
            st.session_state.last_topic = "transaction_blocked"
            st.session_state.last_escalated = True
            st.session_state.pending_feedback = True
            st.rerun()

        # Topic detection
        topic = detect_topic(cleaned)
        if topic != "general" and topic not in st.session_state.topics_discussed:
            st.session_state.topics_discussed.append(topic)

        # RAG + system prompt
        rag_context = retrieve_context(cleaned, retriever)
        adaptation = compute_adaptation_signals(st.session_state.feedback_history)
        system_prompt = build_system_prompt(
            rag_context, st.session_state.topics_discussed, adaptation
        )

        # Build messages for LLM
        messages = [SystemMessage(content=system_prompt)]
        messages.extend(st.session_state.lc_history[-20:])
        messages.append(HumanMessage(content=cleaned))

        # Call LLM with spinner
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = llm.invoke(messages)
                    response = result.content.strip()
                except Exception as e:
                    response = (
                        "I'm sorry, I'm temporarily unable to retrieve a response. "
                        "Please try again in a moment, or call our helpline for immediate assistance."
                    )

        with st.chat_message("assistant"):
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.session_state.lc_history.append(HumanMessage(content=cleaned))
        st.session_state.lc_history.append(AIMessage(content=response))

        escalated = "escalated to a human agent" in response.lower()
        st.session_state.last_response = response
        st.session_state.last_topic = topic
        st.session_state.last_escalated = escalated
        st.session_state.pending_feedback = True

        st.rerun()


if __name__ == "__main__":
    main()
