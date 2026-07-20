import streamlit as st

from src.config import SUPPORTED_SPORTS, DIFFICULTY_LEVELS, is_configured
from src.database import setup_and_populate_db
from src.generator import compile_quiz_data, QuizGenerationError

# ----------------------------------------------------------------------------
# 1. Warm up the vector DB with offline facts on startup (runs once per
#    server process thanks to st.cache_resource).
# ----------------------------------------------------------------------------
@st.cache_resource
def prepare_knowledge_base():
    setup_and_populate_db()
    return True


prepare_knowledge_base()

# ----------------------------------------------------------------------------
# 2. Page configuration
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Sports Quiz Agent", page_icon="🏆", layout="centered")

st.title("🏆 AI-Powered Sports Quiz Generator")
st.caption("Grounded with RAG: ChromaDB historic facts + live DuckDuckGo web search")

if not is_configured():
    st.warning(
        "⚠️ No Groq API key detected. Add `GROQ_API_KEY=...` to a `.env` file "
        "in the project root, then restart the app.",
        icon="⚠️",
    )

# ----------------------------------------------------------------------------
# 3. Sidebar inputs
# ----------------------------------------------------------------------------
st.sidebar.header("Quiz Settings")
sport_choice = st.sidebar.selectbox("Select Sport", SUPPORTED_SPORTS)
difficulty = st.sidebar.select_slider("Select Difficulty", options=DIFFICULTY_LEVELS, value="Medium")
num_questions = st.sidebar.number_input(
    "Number of Questions",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
)

generate_clicked = st.sidebar.button("✨ Generate Fresh Quiz", use_container_width=True, type="primary")
regenerate_clicked = st.sidebar.button("🔄 Regenerate (new questions)", use_container_width=True)

st.sidebar.divider()
st.sidebar.caption(
    "Regenerate asks the model to avoid repeating the questions currently "
    "on screen, so every click gives fresh content for the same sport."
)

# ----------------------------------------------------------------------------
# 4. Session state
# ----------------------------------------------------------------------------
if "quiz_result" not in st.session_state:
    st.session_state.quiz_result = None
if "revealed" not in st.session_state:
    st.session_state.revealed = {}
if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}


def _run_generation(avoid_previous: bool):
    avoid_questions = []
    if avoid_previous and st.session_state.quiz_result:
        avoid_questions = [q.question for q in st.session_state.quiz_result.questions]

    with st.spinner("Fetching historical facts & scouring the live web..."):
        try:
            result = compile_quiz_data(
                sport=sport_choice,
                difficulty=difficulty,
                num_questions=num_questions,
                avoid_questions=avoid_questions,
            )
            st.session_state.quiz_result = result
            st.session_state.revealed = {}
            st.session_state.user_answers = {}
            st.toast("Quiz created successfully!", icon="✅")
        except QuizGenerationError as e:
            error_message = str(e)
            if "quota" in error_message.lower() or "billing" in error_message.lower():
                st.error("Quiz generation is currently blocked by your OpenAI account quota.")
                st.info("Add billing/credits to the OpenAI account behind this API key, or switch to a different key.")
            else:
                st.error(f"Failed to generate quiz: {error_message}")


if generate_clicked:
    _run_generation(avoid_previous=False)

if regenerate_clicked:
    _run_generation(avoid_previous=True)

# ----------------------------------------------------------------------------
# 5. Display the generated quiz
# ----------------------------------------------------------------------------
result = st.session_state.quiz_result

if result:
    st.subheader(f"{result.sport} Quiz — {result.difficulty} difficulty")

    for i, q in enumerate(result.questions):
        st.markdown(f"**Q{i + 1}. {q.question}**")

        option_items = list(q.options.items())
        cols = st.columns(2)
        for idx, (letter, text) in enumerate(option_items):
            cols[idx % 2].write(f"**{letter}.** {text}")

        answer_key = f"answer_{i}"
        answer_options = ["Select an answer", *[letter for letter, _ in option_items]]
        selected_answer = st.selectbox(
            f"Your answer for Q{i + 1}",
            options=answer_options,
            index=0,
            key=answer_key,
        )
        selected_value = None if selected_answer == "Select an answer" else selected_answer
        st.session_state.user_answers[answer_key] = selected_value

        if selected_value is None:
            st.info("📝 Choose an option to check your answer.")
        elif selected_value == q.correct_answer:
            st.success("✅ Correct!")
        else:
            st.warning("❌ Not correct. Try another option.")

        reveal_key = f"reveal_{i}"
        if st.button(f"Show Answer — Q{i + 1}", key=f"btn_{i}"):
            st.session_state.revealed[reveal_key] = True

        if st.session_state.revealed.get(reveal_key):
            correct_text = q.options.get(q.correct_answer, "")
            st.success(f"✅ Correct Answer: **{q.correct_answer}. {correct_text}**")
            st.info(f"💡 {q.explanation}")

        st.divider()

    with st.expander("🔍 Inspect Ground Truth (RAG Context Used)"):
        st.code(result.context_used, language="markdown")

    quiz_markdown_lines = [f"# {result.sport} Quiz ({result.difficulty})\n"]
    for i, q in enumerate(result.questions):
        quiz_markdown_lines.append(f"**Q{i + 1}. {q.question}**")
        for letter, text in q.options.items():
            quiz_markdown_lines.append(f"{letter}. {text}")
        quiz_markdown_lines.append(f"Correct Answer: {q.correct_answer}")
        quiz_markdown_lines.append(f"Explanation: {q.explanation}\n")
    quiz_markdown = "\n".join(quiz_markdown_lines)

    st.download_button(
        "⬇️ Download quiz as text (for social media posting)",
        data=quiz_markdown,
        file_name=f"{result.sport.lower()}_quiz.md",
        mime="text/markdown",
    )
else:
    st.info("Choose a sport and difficulty in the sidebar, then click **Generate Fresh Quiz**.")
