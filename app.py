import streamlit as st
import json
from dotenv import load_dotenv

from utils.pdf_processor import extract_text_from_pdf
from utils.embeddings import create_vector_store
from utils.rag_pipeline import (
    get_relevant_context,
    generate_answer,
    generate_quiz
)

load_dotenv()

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="PrepMate AI",
    page_icon="🎓",
    layout="wide"
)

# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "vector_store": None,
    "chat_history": [],
    "quiz": None,
    "quiz_score": None,
    "quiz_submitted": False,
    "quiz_user_answers": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: #f8fafc;
    color: #1e293b;
}

/* Main Container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Headings */
h1 {
    color: #312e81;
    font-weight: 800;
}

h2, h3 {
    color: #4338ca;
    font-weight: 700;
}

/* Text */
p, label, .stMarkdown {
    color: #334155;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

section[data-testid="stSidebar"] h1 {
    color: #4338ca;
}

/* Sidebar Box Navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 12px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 4px;
    transition: all 0.2s ease;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #eef2ff;
    border-color: #818cf8;
    transform: translateX(3px);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #eef2ff;
    border: 1px solid #6366f1;
    border-left: 4px solid #4f46e5;
    border-radius: 12px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #334155;
    font-weight: 600;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: none;
    transform: translateY(-1px);
}

/* Input Fields */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}

/* File Uploader */
div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px dashed #a5b4fc;
    border-radius: 14px;
    padding: 15px;
}

/* Forms */
div[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 20px;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 16px;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
}

/* Progress Bar */
div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #e2e8f0;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(
        135deg,
        #4338ca 0%,
        #7c3aed 55%,
        #a855f7 100%
    );
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.15);
}

.hero-banner h1 {
    color: white !important;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero-banner p {
    color: #ede9fe !important;
    font-size: 17px;
    line-height: 1.7;
}

.hero-tag {
    background: rgba(255,255,255,0.18);
    color: white;
    padding: 7px 14px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 600;
}

/* Feature Cards */
.feature-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 22px;
    min-height: 170px;
    transition: all 0.25s ease;
}

.feature-card:hover {
    border-color: #818cf8;
    box-shadow: 0 8px 24px rgba(99,102,241,0.10);
    transform: translateY(-3px);
}

.feature-card h3 {
    color: #4338ca;
    font-size: 20px;
}

.feature-card p {
    color: #64748b;
    font-size: 14px;
    line-height: 1.6;
}

/* Section Heading */
.section-heading {
    color: #312e81;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 15px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🎓 PrepMate AI")
st.sidebar.caption("Your AI Study Assistant")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "💬 Ask PDF",
        "🧠 AI Quiz"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

if st.session_state.vector_store is not None:
    st.sidebar.success("✅ PDF Processed")
else:
    st.sidebar.info("📄 Upload a PDF first")

st.sidebar.markdown("---")
st.sidebar.caption("Made with ❤️ using AI")

# ==================================================
# HOME PAGE
# ==================================================

if page == "🏠 Home":

    # HERO BANNER
    st.markdown("""
    <div class="hero-banner">
        <span class="hero-tag">✨ AI POWERED LEARNING</span>
        <h1>Welcome to PrepMate AI</h1>
        <p>
            Your personal AI study companion.<br>
            Upload your notes, ask questions, and test your knowledge
            — all in one place.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # DASHBOARD METRICS
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="📄 PDF Status",
            value=(
                "Ready"
                if st.session_state.vector_store is not None
                else "Not Uploaded"
            )
        )

    with col2:
        st.metric(
            label="💬 Questions Asked",
            value=len(st.session_state.chat_history)
        )

    with col3:
        st.metric(
            label="🧠 Quiz Status",
            value=(
                "Completed"
                if st.session_state.quiz_submitted
                else "Not Attempted"
            )
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # PDF UPLOAD SECTION
    st.markdown(
        '<div class="section-heading">'
        '📤 Upload Your Study Material'
        '</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("### 📚 Upload PDF")

        st.write(
            "Choose your notes, textbook, or study material "
            "to start learning with AI."
        )

        uploaded_file = st.file_uploader(
            "Select your PDF file",
            type=["pdf"],
            key="pdf_uploader"
        )

        if uploaded_file is not None:

            st.info(f"📄 Selected: {uploaded_file.name}")

            if st.button(
                "⚡ Process PDF",
                use_container_width=True
            ):

                with st.spinner("Processing your PDF..."):

                    try:
                        pages = extract_text_from_pdf(uploaded_file)

                        if not pages:
                            st.error("No text found in the PDF.")

                        else:
                            vector_store = create_vector_store(pages)

                            st.session_state.vector_store = vector_store
                            st.session_state.chat_history = []
                            st.session_state.quiz = None
                            st.session_state.quiz_score = None
                            st.session_state.quiz_submitted = False
                            st.session_state.quiz_user_answers = {}

                            st.success("🎉 PDF processed successfully!")

                            st.info(
                                "Now you can use Ask PDF and AI Quiz "
                                "from the sidebar."
                            )

                    except Exception as e:
                        st.error(f"Error processing PDF: {e}")

    st.markdown("<br>", unsafe_allow_html=True)

    # FEATURES SECTION
    st.markdown(
        '<div class="section-heading">'
        '✨ Explore PrepMate AI'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>💬 Ask PDF</h3>
            <p>
                Ask questions from your uploaded notes
                and receive AI-powered answers.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 AI Quiz</h3>
            <p>
                Generate MCQs from your study material
                and evaluate your preparation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📖 Smart Learning</h3>
            <p>
                Review answers, explanations,
                and source page references.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # HOW IT WORKS
    st.markdown(
        '<div class="section-heading">🚀 How It Works</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("""
        **01 — Upload**

        Upload your study PDF.

        **02 — Process**

        Let PrepMate AI understand your document.

        **03 — Learn**

        Ask questions and generate quizzes.

        **04 — Improve**

        Check your quiz score and review explanations.
        """)

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption(
        "🎓 PrepMate AI | Your Personal AI Study Assistant"
    )

# ==================================================
# ASK PDF PAGE
# ==================================================

elif page == "💬 Ask PDF":

    st.title("💬 Ask Questions from Your PDF")

    st.caption("Search your study material using AI.")

    if st.session_state.vector_store is None:

        st.warning(
            "Please upload and process a PDF on the Home page first."
        )

    else:

        st.success("Your PDF is ready!")

        question = st.text_input(
            "Enter your question",
            placeholder="Example: Explain the important concepts..."
        )

        if st.button("🔍 Search & Ask", use_container_width=True):

            if question.strip():

                with st.spinner("Searching your PDF..."):

                    try:
                        context = get_relevant_context(
                            st.session_state.vector_store,
                            question
                        )

                        answer = generate_answer(context, question)

                        # Extract source pages
                        source_pages = []

                        for line in context.splitlines():

                            if line.startswith("[PDF Page "):

                                try:
                                    page_number = int(
                                        line.split("]")[0].replace(
                                            "[PDF Page ", ""
                                        )
                                    )

                                    source_pages.append(page_number)

                                except ValueError:
                                    pass

                        source_pages = sorted(set(source_pages))

                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": answer,
                            "context": context,
                            "sources": source_pages
                        })

                    except Exception as e:
                        st.error(f"Error generating answer: {e}")

            else:
                st.warning("Please enter a question.")

        # LATEST ANSWER

        if st.session_state.chat_history:

            latest = st.session_state.chat_history[-1]

            st.divider()
            st.subheader("📝 Answer")

            st.markdown(latest["answer"])

            if latest["sources"]:
                st.markdown(
                    "**📄 Source Pages:** "
                    + ", ".join(map(str, latest["sources"]))
                )

            with st.expander("📚 View Retrieved PDF Context"):
                st.write(latest["context"])

        # CHAT HISTORY

        st.divider()
        st.subheader("🕘 Chat History")

        if st.session_state.chat_history:

            for i, chat in enumerate(
                reversed(st.session_state.chat_history),
                start=1
            ):

                with st.expander(
                    f"Question {i}: {chat['question']}"
                ):

                    st.markdown("**Answer:**")
                    st.write(chat["answer"])

                    if chat["sources"]:
                        st.markdown(
                            "**Source Pages:** "
                            + ", ".join(map(str, chat["sources"]))
                        )

                    with st.expander("View Context"):
                        st.write(chat["context"])

            if st.button("🗑️ Clear Chat History"):

                st.session_state.chat_history = []
                st.rerun()

        else:
            st.info("No questions asked yet.")

# ==================================================
# AI QUIZ PAGE
# ==================================================

elif page == "🧠 AI Quiz":

    st.title("🧠 AI Quiz")

    st.caption("Test your knowledge with PDF-based MCQs.")

    if st.session_state.vector_store is None:

        st.warning(
            "Please upload and process a PDF on the Home page first."
        )

    else:

        st.markdown("""
        Generate multiple-choice questions from your PDF,
        submit your answers, and review the explanations.
        """)

        st.divider()

        # GENERATE QUIZ

        if st.session_state.quiz is None:

            st.info("Ready to test your knowledge?")

            if st.button(
                "✨ Generate Quiz",
                use_container_width=True
            ):

                with st.spinner("Generating MCQs from your PDF..."):

                    try:
                        quiz_context = get_relevant_context(
                            st.session_state.vector_store,
                            "Generate 5 multiple-choice quiz questions "
                            "covering important topics in the uploaded PDF."
                        )

                        quiz = generate_quiz(
                            quiz_context,
                            num_questions=5
                        )

                        st.session_state.quiz = quiz
                        st.session_state.quiz_score = None
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_user_answers = {}

                        st.rerun()

                    except Exception as e:
                        st.error(f"Error generating quiz: {e}")

        # DISPLAY QUIZ

        else:

            try:
                quiz_data = json.loads(st.session_state.quiz)
                questions = quiz_data["questions"]

                st.subheader("📝 Quiz Questions")

                if not st.session_state.quiz_submitted:

                    with st.form("quiz_form"):

                        answers = {}

                        for i, q in enumerate(questions):

                            st.markdown(
                                f"### Q{i + 1}. {q['question']}"
                            )

                            options = q["options"]

                            answer = st.radio(
                                "Choose your answer:",
                                options=[None, "A", "B", "C", "D"],
                                format_func=lambda x, opts=options: (
                                    "Select an answer"
                                    if x is None
                                    else f"{x}) {opts[x]}"
                                ),
                                key=f"quiz_question_{i}"
                            )

                            answers[i] = answer

                            st.divider()

                        submitted = st.form_submit_button(
                            "✅ Submit Quiz",
                            use_container_width=True
                        )

                    if submitted:

                        if any(
                            answer is None
                            for answer in answers.values()
                        ):

                            st.warning(
                                "Please answer all questions before submitting."
                            )

                        else:

                            score = sum(
                                1
                                for i, q in enumerate(questions)
                                if answers[i] == q["correct_answer"]
                            )

                            st.session_state.quiz_user_answers = answers
                            st.session_state.quiz_score = score
                            st.session_state.quiz_submitted = True

                            st.rerun()

                # QUIZ RESULTS

                if st.session_state.quiz_submitted:

                    score = st.session_state.quiz_score
                    total = len(questions)

                    percentage = (
                        (score / total) * 100
                        if total > 0
                        else 0
                    )

                    st.divider()
                    st.subheader("🏆 Quiz Results")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Your Score",
                            f"{score} / {total}"
                        )

                    with col2:
                        st.metric(
                            "Percentage",
                            f"{percentage:.1f}%"
                        )

                    st.progress(percentage / 100)

                    if percentage >= 80:
                        st.success("Excellent! 🎉 Great job!")

                    elif percentage >= 50:
                        st.info("Good effort! Keep practicing.")

                    else:
                        st.warning("Keep studying and try again!")

                    st.divider()

                    st.subheader("📖 Answer Review")

                    for i, q in enumerate(questions):

                        user_answer = (
                            st.session_state.quiz_user_answers.get(i)
                        )

                        correct_answer = q["correct_answer"]

                        st.markdown(
                            f"### Q{i + 1}. {q['question']}"
                        )

                        if user_answer == correct_answer:

                            st.success(
                                f"Your Answer: {user_answer} — Correct!"
                            )

                        else:

                            st.error(
                                f"Your Answer: {user_answer} — Incorrect"
                            )

                        st.info(
                            f"Correct Answer: {correct_answer}) "
                            f"{q['options'][correct_answer]}"
                        )

                        st.write(
                            "**Explanation:** "
                            + q.get(
                                "explanation",
                                "No explanation provided."
                            )
                        )

                        st.divider()

                    # NEW QUIZ BUTTON

                    if st.button(
                        "🔄 Generate New Quiz",
                        use_container_width=True
                    ):

                        for i in range(len(questions)):

                            key = f"quiz_question_{i}"

                            if key in st.session_state:
                                del st.session_state[key]

                        st.session_state.quiz = None
                        st.session_state.quiz_score = None
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_user_answers = {}

                        st.rerun()

            except Exception as e:
                st.error(f"Error displaying quiz: {e}")