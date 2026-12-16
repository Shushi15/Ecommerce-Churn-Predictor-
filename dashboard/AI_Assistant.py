import streamlit as st
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from chatbot import get_chatbot_response

st.title("🤖 AI Assistant - Churn Assistant")
st.write("Mujhse Churn, RFM, Health Score ke baare me kuch bhi pucho!")

st.markdown("**Aap ye puch sakte ho:**")
st.markdown("""
1. What is churn?
2. Who are high-risk customers?
3. What is health score?
4. What is RFM?
5. How to retain customers?
6. What offer to give?
7. Which model is used?
""")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

q = st.chat_input("Apna question likho...")

if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)

    ans = get_chatbot_response(q)
    st.session_state.messages.append({"role": "assistant", "content": ans})
    with st.chat_message("assistant"):
        st.write(ans)      
