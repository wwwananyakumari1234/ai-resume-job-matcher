# AI-Powered Resume & Job Matcher

An AI/NLP powered web application that compares a candidate resume with a job description, predicts ATS score, recommends suitable job roles, detects missing skills, and gives instant resume improvement suggestions.

## Features

- Upload resume in PDF, DOCX, or TXT format
- Paste resume text manually
- Paste target job description
- Resume-job match score using TF-IDF and Cosine Similarity
- ATS score prediction based on skills, keywords, and resume structure
- Matched skills and missing skills detection
- AI-tailored job role recommendations
- Instant resume improvement suggestions
- Interactive Streamlit dashboard

## Tech Stack

- Python
- Streamlit
- Scikit-learn
- Pandas
- PyPDF2
- python-docx
- NLP
- TF-IDF Vectorization
- Cosine Similarity

## Project Structure

```text
ai-resume-job-matcher/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

This project can be deployed on Streamlit Community Cloud.

## Resume Bullet Points

- Built an AI-powered resume and job matching application using Python, Streamlit, and NLP techniques.
- Implemented TF-IDF vectorization and cosine similarity to calculate resume-job match percentage.
- Designed an ATS score prediction system based on skill match, keyword similarity, and resume structure.
- Added missing skill detection, job role recommendation, and instant resume improvement suggestions.
