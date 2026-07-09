"""
app.py
EduBuddy AI – Intelligent Learning Mentor

Run:
streamlit run app.py
"""
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))

# ------------------------------------------------------------
# Streamlit Config
# ------------------------------------------------------------
st.set_page_config(
    page_title="EduBuddy AI",
    page_icon="🎓",
    layout="wide",
)

# ------------------------------------------------------------
# Session State
# ------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "doc_index" not in st.session_state:
    st.session_state.doc_index = {
        "chunks": [],
        "embeddings": None
    }

if "doc_name" not in st.session_state:
    st.session_state.doc_name = None

if "full_doc_text" not in st.session_state:
    st.session_state.full_doc_text = ""

if "quiz" not in st.session_state:
    st.session_state.quiz = None

if "quiz_answers" not in st.session_state:
    st.session_state.quiz_answers = {}

if "quiz_topic" not in st.session_state:
    st.session_state.quiz_topic = ""

if "flashcards" not in st.session_state:
    st.session_state.flashcards = None

if "scores_history" not in st.session_state:
    st.session_state.scores_history = []

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
st.sidebar.title("🎓 EduBuddy AI")

st.sidebar.markdown("""
### Welcome 👋

Choose a module from the menu below.
""")

page = st.sidebar.radio(
    "Choose Module",
    [
        "💬 Chat Tutor",
        "📄 Document Q&A",
        "📝 Quiz Generator",
        "🃏 Flashcards",
        "📊 Progress Dashboard",
    ],
)

# ============================================================
# CHAT TUTOR
# ============================================================
if page == "💬 Chat Tutor":

    st.header("💬 Chat Tutor")

    st.caption(
        "Ask any academic question. EduBuddy explains concepts step by step."
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask your question...")

    if prompt:

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        context = None

        if st.session_state.doc_index["chunks"]:
            context = rag.retrieve(
                prompt,
                st.session_state.doc_index,
            )

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    answer = groq_client.chat_with_tutor(
                        st.session_state.chat_history,
                        context=context,
                    )

                    st.markdown(answer)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )

                except Exception as e:
                    st.error(str(e))

    if st.button("🗑️ Clear Chat"):

        st.session_state.chat_history = []

        st.rerun()

# ============================================================
# DOCUMENT Q&A
# ============================================================
elif page == "📄 Document Q&A":

    st.header("📄 Document Q&A")

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
    )

    if uploaded_file and uploaded_file.name != st.session_state.doc_name:

        with st.spinner("Reading document..."):

            if uploaded_file.type == "application/pdf":
                text = rag.extract_text_from_pdf(uploaded_file)
            else:
                text = uploaded_file.read().decode()

            st.session_state.doc_index = rag.build_index(text)
            st.session_state.doc_name = uploaded_file.name
            st.session_state.full_doc_text = text

        st.success("Document indexed successfully!")

    if st.session_state.doc_name:

        st.info(
            f"Current Document: {st.session_state.doc_name}"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button("📋 Summarize"):

                with st.spinner("Summarizing..."):

                    try:

                        summary = groq_client.summarize_document(
                        st.session_state.full_doc_text
)

                        st.success(summary)

                    except Exception as e:
                        st.error(str(e))

        with col2:

            if st.button("🗑️ Remove Document"):

                st.session_state.doc_index = {
                    "chunks": [],
                    "embeddings": None,
                }

                st.session_state.doc_name = None
                st.session_state.full_doc_text = ""

                st.rerun()

        question = st.text_input(
            "Ask anything from this document"
        )

        if question:

            with st.spinner("Searching..."):

                try:

                    context = rag.retrieve(
                        question,
                        st.session_state.doc_index,
                    )

                    answer = groq_client.chat_with_tutor(
                        [
                            {
                                "role": "user",
                                "content": question,
                            }
                        ],
                        context=context,
                    )

                    st.subheader("Answer")

                    st.write(answer)

                    with st.expander("Retrieved Context"):

                        st.write(context)

                except Exception as e:

                    st.error(str(e))
                    # ============================================================
# QUIZ GENERATOR
# ============================================================
elif page == "📝 Quiz Generator":

    st.header("📝 Quiz Generator")
    st.caption("Generate an AI-powered quiz on any topic.")

    col1, col2, col3 = st.columns(3)

    with col1:
        topic = st.text_input(
            "Topic",
            placeholder="e.g. Machine Learning",
        )

    with col2:
        num_questions = st.slider(
            "Questions",
            3,
            10,
            5,
        )

    with col3:
        difficulty = st.selectbox(
            "Difficulty",
            [
                "easy",
                "medium",
                "hard",
            ],
        )

    if st.button("🎯 Generate Quiz", type="primary"):

        if not topic.strip():
            st.warning("Please enter a topic.")
        else:

            with st.spinner("Generating quiz using Groq..."):

                try:

                    st.session_state.quiz = (
                        groq_client.generate_quiz(
                            topic,
                            num_questions,
                            difficulty,
                        )
                    )

                    st.session_state.quiz_topic = topic
                    st.session_state.quiz_answers = {}

                    st.success("Quiz generated successfully!")

                except Exception as e:

                    st.error(str(e))

    if st.session_state.quiz:

        st.divider()

        with st.form("quiz_form"):

            for i, question in enumerate(st.session_state.quiz):

                st.markdown(
                    f"### Q{i+1}. {question['question']}"
                )

                choice = st.radio(
                    "Choose one",
                    question["options"],
                    key=f"quiz_{i}",
                    label_visibility="collapsed",
                )

                st.session_state.quiz_answers[i] = (
                    question["options"].index(choice)
                )

            submitted = st.form_submit_button(
                "✅ Submit Quiz"
            )

        if submitted:

            score = 0

            st.divider()

            for i, question in enumerate(
                st.session_state.quiz
            ):

                correct = question["answer_index"]

                selected = st.session_state.quiz_answers.get(i)

                if selected == correct:

                    score += 1

                    st.success(
                        f"Q{i+1}: Correct ✅\n\n"
                        f"{question['explanation']}"
                    )

                else:

                    st.error(
                        f"Q{i+1}: Incorrect ❌"
                    )

                    st.info(
                        f"Correct Answer: "
                        f"{question['options'][correct]}"
                    )

                    st.caption(
                        question["explanation"]
                    )

            st.metric(
                "Final Score",
                f"{score}/{len(st.session_state.quiz)}",
            )

            st.session_state.scores_history.append(
                {
                    "topic": st.session_state.quiz_topic,
                    "score": score,
                    "total": len(
                        st.session_state.quiz
                    ),
                }
            )

# ============================================================
# FLASHCARDS
# ============================================================
elif page == "🃏 Flashcards":

    st.header("🃏 Flashcard Generator")

    col1, col2 = st.columns(2)

    with col1:

        flash_topic = st.text_input(
            "Topic",
            placeholder="e.g. Operating System",
        )

    with col2:

        num_cards = st.slider(
            "Cards",
            4,
            15,
            8,
        )

    if st.button(
        "Generate Flashcards",
        type="primary",
    ):

        if not flash_topic.strip():

            st.warning(
                "Please enter a topic."
            )

        else:

            with st.spinner(
                "Generating flashcards..."
            ):

                try:

                    st.session_state.flashcards = (
                        groq_client.generate_flashcards(
                            flash_topic,
                            num_cards,
                        )
                    )

                except Exception as e:

                    st.error(str(e))

    if st.session_state.flashcards:

        st.divider()

        cols = st.columns(2)

        for i, card in enumerate(
            st.session_state.flashcards
        ):

            with cols[i % 2]:

                with st.expander(
                    f"📘 {card['front']}"
                ):

                    st.write(card["back"])

# ============================================================
# PROGRESS DASHBOARD
# ============================================================
elif page == "📊 Progress Dashboard":

    st.header("📊 Progress Dashboard")

    if not st.session_state.scores_history:

        st.info(
            "Complete some quizzes to track your progress."
        )

    else:

        total_quizzes = len(
            st.session_state.scores_history
        )

        average = (
            sum(
                q["score"] / q["total"]
                for q in st.session_state.scores_history
            )
            / total_quizzes
            * 100
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Quizzes Taken",
                total_quizzes,
            )

        with col2:
            st.metric(
                "Average Score",
                f"{average:.1f}%",
            )

        st.divider()

        st.subheader("Quiz History")

        for quiz in reversed(
            st.session_state.scores_history
        ):

            percentage = (
                quiz["score"]
                / quiz["total"]
                * 100
            )

            st.write(
                f"**{quiz['topic']}**"
            )

            st.progress(
                percentage / 100
            )

            st.caption(
                f"{quiz['score']} / {quiz['total']} "
                f"({percentage:.1f}%)"
            )
