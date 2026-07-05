import re
import io
from datetime import datetime

import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="AI Resume & Job Matcher",
    page_icon="📄",
    layout="wide"
)


SKILLS = [
    "python", "java", "c++", "c", "sql", "mysql", "postgresql", "mongodb",
    "html", "css", "javascript", "typescript", "react", "node.js", "express",
    "flask", "django", "fastapi", "streamlit", "bootstrap", "tailwind",
    "data structures", "algorithms", "dsa", "oops", "object oriented programming",
    "dbms", "operating system", "computer networks", "git", "github",
    "machine learning", "deep learning", "data analysis", "data analytics",
    "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "tensorflow",
    "pytorch", "nlp", "natural language processing", "excel", "power bi",
    "tableau", "statistics", "probability", "api", "rest api", "cloud",
    "aws", "azure", "docker", "linux", "problem solving"
]

JOB_ROLES = {
    "Software Developer": """
    Python Java C++ SQL Data Structures Algorithms OOPS DBMS Operating System
    Git GitHub REST API Flask Django Problem Solving Software Development
    """,
    "Data Analyst": """
    Python SQL Excel Power BI Tableau Pandas NumPy Matplotlib Statistics
    Data Cleaning Data Visualization Data Analytics Dashboard Reporting
    """,
    "Machine Learning Engineer": """
    Python Machine Learning Deep Learning Scikit-learn Pandas NumPy TensorFlow
    PyTorch NLP Data Preprocessing Model Evaluation Statistics
    """,
    "Full Stack Developer": """
    HTML CSS JavaScript React Node.js Express MongoDB SQL REST API Git GitHub
    Frontend Backend Database Web Development
    """,
    "Infosys Specialist Programmer": """
    Python Java C++ Data Structures Algorithms OOPS DBMS SQL Operating System
    Problem Solving Coding Git Software Engineering
    """
}


def clean_text(text):
    """Lowercase text and remove unnecessary symbols."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9+#.\s-]", " ", text)
    return text.strip()


def extract_text_from_pdf(uploaded_file):
    """Extract text from uploaded PDF file."""
    try:
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
        return text.strip()
    except Exception as error:
        st.error(f"Could not read PDF file: {error}")
        return ""


def extract_text_from_docx(uploaded_file):
    """Extract text from uploaded DOCX file."""
    try:
        document = Document(uploaded_file)
        text = " ".join([paragraph.text for paragraph in document.paragraphs])
        return text.strip()
    except Exception as error:
        st.error(f"Could not read DOCX file: {error}")
        return ""


def get_resume_text(uploaded_file, pasted_text):
    """Return resume text from upload or pasted text."""
    if pasted_text.strip():
        return pasted_text.strip()

    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)

    if file_name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)

    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    st.warning("Please upload PDF, DOCX, or TXT file only.")
    return ""


def calculate_similarity(text_one, text_two):
    """Calculate cosine similarity using TF-IDF."""
    text_one = clean_text(text_one)
    text_two = clean_text(text_two)

    if not text_one or not text_two:
        return 0

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([text_one, text_two])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2)


def extract_skills(text):
    """Extract known technical skills from text."""
    cleaned = clean_text(text)
    found_skills = []

    for skill in SKILLS:
        skill_pattern = re.escape(skill.lower())
        if re.search(r"\b" + skill_pattern + r"\b", cleaned):
            found_skills.append(skill)

    return sorted(set(found_skills))


def calculate_ats_score(resume_text, job_description):
    """Predict ATS score using skill match, keyword similarity, and resume structure."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)

    if jd_skills:
        skill_score = len(set(resume_skills).intersection(set(jd_skills))) / len(jd_skills) * 50
    else:
        skill_score = 20

    similarity_score = calculate_similarity(resume_text, job_description) * 0.30

    structure_keywords = [
        "education", "skills", "projects", "experience", "internship",
        "certifications", "achievements", "github", "linkedin"
    ]

    resume_lower = resume_text.lower()
    structure_score = 0

    for keyword in structure_keywords:
        if keyword in resume_lower:
            structure_score += 2.2

    structure_score = min(structure_score, 20)

    total_score = skill_score + similarity_score + structure_score
    return round(min(total_score, 100), 2)


def get_match_label(score):
    """Return match category based on score."""
    if score >= 75:
        return "High Match"
    if score >= 50:
        return "Medium Match"
    return "Low Match"


def generate_improvements(resume_text, job_description):
    """Generate instant resume improvement suggestions."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(job_description)
    missing_skills = sorted(set(jd_skills) - set(resume_skills))

    suggestions = []

    if missing_skills:
        suggestions.append(
            "Add these job-relevant skills if you know them: "
            + ", ".join(missing_skills[:8])
        )

    if "project" not in resume_text.lower() and "projects" not in resume_text.lower():
        suggestions.append("Add a Projects section with 2 strong technical projects.")

    if "github" not in resume_text.lower():
        suggestions.append("Add your GitHub profile link to improve technical credibility.")

    if "linkedin" not in resume_text.lower():
        suggestions.append("Add your LinkedIn profile link.")

    if not re.search(r"\d+%|\d+\+|\d+ projects|\d+ users|\d+ records", resume_text.lower()):
        suggestions.append("Add measurable results, numbers, percentages, or performance metrics.")

    if len(resume_text.split()) < 250:
        suggestions.append("Resume content looks short. Add more details about skills, projects, and experience.")

    if not suggestions:
        suggestions.append("Your resume already contains many relevant keywords. Improve bullet clarity and quantify impact.")

    return suggestions, missing_skills


def get_job_recommendations(resume_text):
    """Recommend job roles based on resume similarity with predefined role templates."""
    results = []

    for role, role_description in JOB_ROLES.items():
        score = calculate_similarity(resume_text, role_description)
        results.append({
            "Job Role": role,
            "Match Score": score,
            "Fit Level": get_match_label(score)
        })

    results = sorted(results, key=lambda item: item["Match Score"], reverse=True)
    return pd.DataFrame(results)


def show_score_card(title, value, help_text):
    """Display metric card."""
    st.metric(label=title, value=value, help=help_text)


st.title("📄 AI-Powered Resume & Job Matcher")
st.write(
    "Upload your resume, compare it with a job description, predict ATS score, "
    "find missing skills, and get instant improvement suggestions."
)

with st.sidebar:
    st.header("⚙️ How to Use")
    st.write("1. Upload your resume or paste resume text.")
    st.write("2. Paste the target job description.")
    st.write("3. Click **Analyze Resume**.")
    st.write("4. Check match score, ATS score, missing skills, and job recommendations.")
    st.divider()
    st.write("Built using Python, Streamlit, NLP, TF-IDF, and Cosine Similarity.")

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("1️⃣ Resume Input")
    uploaded_resume = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"]
    )

    pasted_resume = st.text_area(
        "Or paste resume text here",
        height=260,
        placeholder="Paste your resume text here..."
    )

with right_col:
    st.subheader("2️⃣ Job Description")
    job_description = st.text_area(
        "Paste Job Description",
        height=335,
        placeholder="Paste the job description here..."
    )

analyze_button = st.button("🚀 Analyze Resume", use_container_width=True)

if analyze_button:
    resume_text = get_resume_text(uploaded_resume, pasted_resume)

    if not resume_text:
        st.error("Please upload or paste your resume.")
    elif not job_description.strip():
        st.error("Please paste a job description.")
    else:
        match_score = calculate_similarity(resume_text, job_description)
        ats_score = calculate_ats_score(resume_text, job_description)
        match_label = get_match_label(match_score)

        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(job_description)
        matched_skills = sorted(set(resume_skills).intersection(set(jd_skills)))
        suggestions, missing_skills = generate_improvements(resume_text, job_description)
        job_recommendations = get_job_recommendations(resume_text)

        st.success("Resume analysis completed successfully!")

        score_col1, score_col2, score_col3 = st.columns(3)

        with score_col1:
            show_score_card(
                "Resume-Job Match",
                f"{match_score}%",
                "Similarity between resume and job description."
            )

        with score_col2:
            show_score_card(
                "ATS Score Prediction",
                f"{ats_score}%",
                "Estimated ATS friendliness based on skills, structure, and keywords."
            )

        with score_col3:
            show_score_card(
                "Fit Category",
                match_label,
                "Overall job fit level."
            )

        st.divider()

        tab1, tab2, tab3, tab4 = st.tabs([
            "✅ Matched Skills",
            "⚠️ Missing Skills",
            "💡 Improvements",
            "🎯 Job Matches"
        ])

        with tab1:
            st.subheader("Matched Skills")
            if matched_skills:
                st.write(", ".join(matched_skills))
            else:
                st.warning("No strong skill overlap found. Add job-specific keywords to your resume.")

        with tab2:
            st.subheader("Missing Skills")
            if missing_skills:
                for skill in missing_skills:
                    st.write(f"- {skill}")
            else:
                st.success("No major missing skills detected from the predefined skill list.")

        with tab3:
            st.subheader("Instant Resume Improvement Suggestions")
            for index, suggestion in enumerate(suggestions, start=1):
                st.write(f"{index}. {suggestion}")

            st.info(
                "Tip: Do not add fake skills. Add only those skills that you can explain in interview."
            )

        with tab4:
            st.subheader("AI-Tailored Job Role Recommendations")
            st.dataframe(job_recommendations, use_container_width=True)

        st.divider()

        with st.expander("📌 Analysis Summary"):
            st.write(f"Analysis generated on: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
            st.write(f"Total resume skills found: {len(resume_skills)}")
            st.write(f"Total job description skills found: {len(jd_skills)}")
            st.write(f"Matched skills count: {len(matched_skills)}")
            st.write(f"Missing skills count: {len(missing_skills)}")
else:
    st.info("Upload/paste your resume and job description, then click Analyze Resume.")
