import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os
import time

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

# --- OpenTelemetry setup ---
resource = Resource(attributes={"service.name": "ai-assistant-observability"})
provider = TracerProvider(resource=resource)
exporter = OTLPSpanExporter(endpoint="localhost:4317", insecure=True)
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer(__name__)
# --- end setup ---

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(
    page_title="AI Assistant — Observability Demo",
    page_icon="🔍",
    layout="wide"
)

# --- Custom styling ---
st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    .stat-box {
        background-color: #1a1d24;
        border: 1px solid #2d313c;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .stat-label { color: #8b8f98; font-size: 13px; }
    .stat-value { color: #ffffff; font-size: 24px; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

# --- Session state setup ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "total_duration" not in st.session_state:
    st.session_state.total_duration = 0.0

# --- Sidebar: live observability stats ---
with st.sidebar:
    st.markdown("### 📊 Live Stats")
    st.markdown(f"""
        <div class="stat-box">
            <div class="stat-label">Total Queries</div>
            <div class="stat-value">{st.session_state.total_queries}</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Total Cost (USD)</div>
            <div class="stat-value">${st.session_state.total_cost:.6f}</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Avg Latency</div>
            <div class="stat-value">{(st.session_state.total_duration / st.session_state.total_queries):.2f}s</div>
        </div>
    """ if st.session_state.total_queries > 0 else """
        <div class="stat-box">
            <div class="stat-label">Total Queries</div>
            <div class="stat-value">0</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Total Cost (USD)</div>
            <div class="stat-value">$0.00</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔗 About")
    st.caption("Every message here is traced end-to-end with OpenTelemetry and streamed to a self-hosted SigNoz instance — query text, LLM latency, token usage, and cost are all captured per request.")
    st.caption("Model: `llama-3.3-70b-versatile` via Groq")

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.total_cost = 0.0
        st.session_state.total_queries = 0
        st.session_state.total_duration = 0.0
        st.rerun()

# --- Main chat area ---
st.title("🔍 AI Assistant — Observability Demo")
st.caption("Ask anything. Every step of this conversation is being traced in SigNoz.")

if len(st.session_state.messages) == 0:
    st.info("👋 Start a conversation below — try asking a question, then a follow-up that only makes sense with context!")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask something...")

if user_input:
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with tracer.start_as_current_span("user_query") as query_span:
        query_span.set_attribute("user.input", user_input)
        query_span.set_attribute("conversation.turn_number", len(st.session_state.messages))

        answer = None
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                with tracer.start_as_current_span("call_groq_api") as api_span:
                    start = time.time()
                    try:
                        response = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=st.session_state.messages
                        )
                        duration = time.time() - start
                        api_span.set_attribute("llm.duration_seconds", duration)
                        api_span.set_attribute("llm.model", "llama-3.3-70b-versatile")

                        if response.usage:
                            prompt_tokens = response.usage.prompt_tokens
                            completion_tokens = response.usage.completion_tokens
                            api_span.set_attribute("llm.tokens.total", response.usage.total_tokens)
                            api_span.set_attribute("llm.tokens.prompt", prompt_tokens)
                            api_span.set_attribute("llm.tokens.completion", completion_tokens)

                            input_cost = (prompt_tokens / 1_000_000) * 0.59
                            output_cost = (completion_tokens / 1_000_000) * 0.79
                            total_cost = input_cost + output_cost
                            api_span.set_attribute("llm.cost.usd", round(total_cost, 8))

                            st.session_state.total_cost += total_cost
                            st.session_state.total_duration += duration
                        st.session_state.total_queries += 1

                        answer = response.choices[0].message.content
                    except Exception as e:
                        duration = time.time() - start
                        api_span.set_attribute("llm.duration_seconds", duration)
                        api_span.record_exception(e)
                        api_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
                        answer = "Sorry, something went wrong while contacting the AI. Please try again."
                        st.session_state.total_queries += 1

            if answer:
                query_span.set_attribute("llm.response_length", len(answer))
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
