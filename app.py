# app.py
import streamlit as st
import os
from ir_retriever import SimpleIR, DATA_DIR
from gemini_client import GeminiClient
from utils import pretty_display_quiz

# Streamlit page setup
st.set_page_config(page_title='QuizGen — Gemini + IR (PDF Support)', layout='wide')
st.title('📚 QuizGen — AI-Powered Quiz Generator')
st.markdown('Generate MCQ quizzes from PDF documents and text files using Gemini AI')

# Check for documents in data folder
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR, exist_ok=True)

existing_files = []
if os.path.exists(DATA_DIR):
    existing_files = [f for f in os.listdir(DATA_DIR) if f.endswith(('.pdf', '.txt'))]

# Sidebar - Document status
st.sidebar.header('📄 Available Documents')
if existing_files:
    st.sidebar.success(f'✅ Found {len(existing_files)} document(s)')
    with st.sidebar.expander("View document list", expanded=True):
        for fn in existing_files:
            file_type = "📕 PDF" if fn.endswith('.pdf') else "📄 TXT"
            st.text(f"{file_type} {fn}")
else:
    st.sidebar.warning('⚠️ No documents found!')
    st.sidebar.info(f'Please add PDF or TXT files to:\n`{DATA_DIR}`')

st.sidebar.markdown("---")

# Quiz generation settings
st.sidebar.header('⚙️ Quiz Configuration')

query = st.sidebar.text_input(
    '🔍 Search Topic',
    value='',
    placeholder='e.g., photosynthesis, algorithms, history',
    help="Enter a topic to search for relevant content in your documents"
)

num_q = st.sidebar.number_input(
    '📝 Number of Questions',
    min_value=1,
    max_value=15,
    value=5,
    help="How many questions to generate"
)

difficulty = st.sidebar.selectbox(
    '⭐ Difficulty Level',
    options=['easy', 'medium', 'hard'],
    index=1,
    help="Difficulty level of the questions"
)

model_choice = st.sidebar.selectbox(
    '🤖 Gemini Model',
    options=['gemini-2.5-flash', 'gemini-2.5-pro'],
    help="Flash is faster, Pro is more accurate"
)

api_key = st.sidebar.text_input(
    '🔑 GEMINI_API_KEY',
    type='password',
    help="Enter your Gemini API key or leave blank to use .env file"
)

st.sidebar.markdown("---")

# Main content area
if not existing_files:
    st.warning('⚠️ No documents found in the data folder!')
    st.markdown("""
    ### 📖 How to add documents:
    
    1. Navigate to your project folder
    2. Look for the `data/` directory (it will be created automatically)
    3. Copy your PDF or TXT files into the `data/` folder
    4. Refresh this page
    
    **Example structure:**
    ```
    your_project/
    ├── app.py
    ├── data/
    │   ├── biology_notes.pdf
    │   ├── history_chapter.pdf
    │   └── programming_guide.txt
    └── ...
    ```
    """)
else:
    # Show instructions
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🎯 How to use:")
        st.markdown("""
        1. **Documents are loaded** from the `data/` folder automatically
        2. **Enter a topic** to search within your documents
        3. **Configure settings** in the sidebar
        4. **Click "Generate Quiz"** below
        5. **Take the quiz** and check your answers!
        """)
    
    with col2:
        st.info(f"""
        **Current Configuration:**
        - 📁 Documents: {len(existing_files)}
        - 🤖 Model: {model_choice}
        - 📝 Questions: {num_q}
        - ⭐ Difficulty: {difficulty.title()}
        """)
    
    st.markdown("---")
    
    # Generate quiz button
    generate_col1, generate_col2, generate_col3 = st.columns([1, 2, 1])
    with generate_col2:
        generate_button = st.button('🚀 Generate Quiz', type='primary', use_container_width=True)
    
    if generate_button:
        if not query:
            st.warning('⚠️ Please enter a topic or search query in the sidebar')
        else:
            with st.spinner('🔍 Analyzing documents and retrieving relevant passages...'):
                ir = SimpleIR()
                results = ir.retrieve(query, topk=5)
                passages = [p for p, score in results]
    
            if not passages:
                st.error('❌ No relevant passages found. Try a different search query or check if your documents contain related content.')
            else:
                # Show retrieved passages
                with st.expander('📖 View Retrieved Passages', expanded=False):
                    st.markdown("*These passages were selected as most relevant to your query:*")
                    for i, (passage, score) in enumerate(results, 1):
                        st.markdown(f"**Passage {i}** — Relevance Score: {score:.4f}")
                        st.text(passage[:500] + ('...' if len(passage) > 500 else ''))
                        st.markdown("---")
    
                # Call Gemini
                try:
                    client = GeminiClient(api_key=api_key or None, model=model_choice)
                    with st.spinner('🤖 Generating questions with Gemini AI...'):
                        questions = client.generate_quiz_from_passages(
                            passages, 
                            topic=query, 
                            max_questions=num_q,
                            difficulty=difficulty
                        )
    
                    if not questions:
                        st.error('❌ Failed to generate questions. Please try again or check your API key.')
                    else:
                        st.success(f'✅ Successfully generated {len(questions)} question(s)!')
                        
                        # Store questions in session state
                        st.session_state['questions'] = questions
                        st.session_state['user_answers'] = {}
                        st.session_state['submitted'] = {}
                        
                        # Show raw JSON
                        with st.expander('📄 View Raw JSON Output', expanded=False):
                            st.code(pretty_display_quiz(questions), language='json')
    
                except Exception as e:
                    st.error(f'❌ Error generating quiz: {str(e)}')
                    st.info('💡 Make sure your GEMINI_API_KEY is valid and you have internet connection.')

# Display quiz if questions exist in session state
if 'questions' in st.session_state and st.session_state['questions']:
    st.markdown("---")
    st.header('📝 Take the Quiz')
    
    questions = st.session_state['questions']
    
    # Initialize session state for answers
    if 'user_answers' not in st.session_state:
        st.session_state['user_answers'] = {}
    if 'submitted' not in st.session_state:
        st.session_state['submitted'] = {}
    
    # Display each question
    for idx, q in enumerate(questions):
        with st.container():
            st.subheader(f"Question {idx+1} of {len(questions)}")
            st.markdown(f"**{q['question']}**")
            
            if q.get('category') and q['category'] != 'Not specified':
                st.caption(f"📌 Category: {q['category']}")
            
            # Get options
            options = q.get('options', {})
            option_keys = sorted(options.keys())
            option_values = [options[k] for k in option_keys]
            
            # Radio button for selection
            choice = st.radio(
                f"Select your answer:",
                options=option_values,
                key=f'q{idx}_radio',
                index=None
            )
            
            # Submit button
            col1, col2 = st.columns([1, 5])
            with col1:
                submit_clicked = st.button(f'Submit', key=f'submit_{idx}', type='secondary')
            
            if submit_clicked:
                if choice:
                    st.session_state['user_answers'][idx] = choice
                    st.session_state['submitted'][idx] = True
                    st.rerun()
                else:
                    st.warning('⚠️ Please select an answer first')
            
            # Show feedback if submitted
            if st.session_state['submitted'].get(idx, False):
                correct_answer_key = q['correct_answer']
                correct_answer_value = options[correct_answer_key]
                user_answer = st.session_state['user_answers'].get(idx)
                
                if user_answer == correct_answer_value:
                    st.success(f'✅ **Correct!** Well done!')
                else:
                    st.error(f'❌ **Incorrect**')
                    st.info(f'**Correct answer:** {correct_answer_key}) {correct_answer_value}')
                
                if q.get('explanation'):
                    with st.expander("💡 View Explanation"):
                        st.markdown(q['explanation'])
            
            st.markdown("---")
    
    # Score summary
    if st.session_state['submitted']:
        total_submitted = len(st.session_state['submitted'])
        correct_count = sum(
            1 for idx in st.session_state['submitted']
            if st.session_state['user_answers'].get(idx) == 
               questions[idx]['options'][questions[idx]['correct_answer']]
        )
        
        percentage = (correct_count/total_submitted*100) if total_submitted > 0 else 0
        
        st.markdown("### 📊 Quiz Results")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Score", f"{correct_count}/{total_submitted}")
        with col2:
            st.metric("Percentage", f"{percentage:.1f}%")
        with col3:
            st.metric("Correct", correct_count)
        with col4:
            st.metric("Incorrect", total_submitted - correct_count)
        
        # Performance message
        if percentage == 100:
            st.balloons()
            st.success("🎉 Perfect score! Excellent work!")
        elif percentage >= 80:
            st.success("🌟 Great job! You did very well!")
        elif percentage >= 60:
            st.info("👍 Good effort! Keep practicing!")
        else:
            st.warning("💪 Keep studying! You'll do better next time!")
        
        # Reset button
        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            if st.button('🔄 Take New Quiz', type='primary', use_container_width=True):
                st.session_state['user_answers'] = {}
                st.session_state['submitted'] = {}
                if 'questions' in st.session_state:
                    del st.session_state['questions']
                st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p>💡 <strong>Tip:</strong> Add more documents to the <code>data/</code> folder to expand your quiz content</p>
    <p>Powered by Gemini AI 🤖 | Built with Streamlit ❤️</p>
</div>
""", unsafe_allow_html=True)