import pdfplumber
import spacy
from transformers import BertTokenizer, BertModel
import torch
from flask import Flask, request, render_template, redirect, url_for, session
import os
from werkzeug.utils import secure_filename


app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'resumeanalyzersecret'
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

nlp = spacy.load('en_core_web_sm')
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertModel.from_pretrained('bert-base-uncased')

def extract_text_from_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ''
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                # Clean up text: remove extra spaces, normalize encoding
                page_text = page_text.encode('utf-8', errors='ignore').decode('utf-8')
                page_text = ' '.join(page_text.split())
                text += page_text + '\n'
    return text

def extract_keywords(text):
    doc = nlp(text)
    # Use entity recognition for skills
    skills = [ent.text for ent in doc.ents if ent.label_ in ['SKILL', 'ORG', 'PRODUCT']]
    # Fallback to noun chunks if no skills found
    if not skills:
        skills = [chunk.text for chunk in doc.noun_chunks]
    # Normalize: lowercase, strip spaces
    skills = [s.lower().strip() for s in skills]
    return list(set(skills))

def semantic_similarity(text1, text2):
    inputs1 = tokenizer(text1, return_tensors='pt', truncation=True, max_length=512)
    inputs2 = tokenizer(text2, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        emb1 = bert_model(**inputs1).last_hidden_state.mean(dim=1)
        emb2 = bert_model(**inputs2).last_hidden_state.mean(dim=1)
    return torch.nn.functional.cosine_similarity(emb1, emb2).item()

def analyze_resume(resume_keywords, job_keywords, resume_text):
    suggestions = []
    skills_to_improve = []
    resume_set = set([kw.lower().strip() for kw in resume_keywords])
    job_set = set([kw.lower().strip() for kw in job_keywords])
    # Fuzzy matching for skills (simple substring match)
    missing_skills = []
    for skill in job_set:
        if not any(skill in r for r in resume_set):
            missing_skills.append(skill)

    # Section checks
    sections = ['education', 'experience', 'skills', 'projects', 'certifications', 'contact']
    missing_sections = [s.capitalize() for s in sections if s not in resume_text.lower()]
    if missing_sections:
        suggestions.append(f"Missing sections: {', '.join(missing_sections)}. Consider adding them.")

    # Grammar and spelling (simple check)
    doc = nlp(resume_text)
    grammar_errors = [sent.text for sent in doc.sents if len(sent.text.split()) > 0 and not sent.text[0].isupper()]
    if grammar_errors:
        suggestions.append("Some sentences may have grammar or capitalization issues. Review your resume for clarity.")

    # Impact statement detection
    impact_keywords = ['achieved', 'improved', 'led', 'managed', 'increased', 'reduced', 'designed', 'implemented']
    impact_count = sum(resume_text.lower().count(word) for word in impact_keywords)
    if impact_count < 2:
        suggestions.append("Add more quantified impact statements (e.g., 'achieved', 'improved', 'led').")

    # ATS parse rate simulation (basic)
    ats_keywords = ['email', 'phone', 'education', 'skills', 'experience']
    ats_score = sum(1 for k in ats_keywords if k in resume_text.lower()) / len(ats_keywords)
    if ats_score < 0.8:
        suggestions.append("Your resume may not be fully ATS compatible. Ensure all key info is present and clearly labeled.")

    # Skills to improve
    if missing_skills:
        suggestions.append("Add or highlight these skills in your resume:")
        skills_to_improve.extend(missing_skills)
    else:
        suggestions.append("Your resume matches the job description well!")
    if len(resume_keywords) < 10:
        suggestions.append("Consider adding more details and skills to your resume.")
    return suggestions, skills_to_improve

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        resume_file = request.files['resume']
        job_desc = request.form['job_desc']
        if resume_file and job_desc:
            filename = secure_filename(resume_file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            resume_file.save(filepath)
            resume_text = extract_text_from_pdf(filepath)
            resume_keywords = extract_keywords(resume_text)
            job_keywords = extract_keywords(job_desc)
            similarity = semantic_similarity(' '.join(resume_keywords), ' '.join(job_keywords))
            suggestions, skills_to_improve = analyze_resume(resume_keywords, job_keywords, resume_text)

            # Realistic scoring logic
            score = similarity * 100 if similarity > 0 else 0
            sections = ['education', 'experience', 'skills', 'projects', 'certifications', 'contact']
            missing_sections = [s for s in sections if s not in resume_text.lower()]
            score -= len(missing_sections) * 4
            doc = nlp(resume_text)
            grammar_errors = [sent.text for sent in doc.sents if len(sent.text.split()) > 0 and not sent.text[0].isupper()]
            score -= len(grammar_errors) * 1
            impact_keywords = ['achieved', 'improved', 'led', 'managed', 'increased', 'reduced', 'designed', 'implemented']
            impact_count = sum(resume_text.lower().count(word) for word in impact_keywords)
            if impact_count < 2:
                score -= 5
            ats_keywords = ['email', 'phone', 'education', 'skills', 'experience']
            ats_score = sum(1 for k in ats_keywords if k in resume_text.lower()) / len(ats_keywords)
            if ats_score < 0.8:
                score -= 5
            score -= len(skills_to_improve) * 1
            penalty_count = 0
            if len(missing_sections) > 0:
                penalty_count += 1
            if len(grammar_errors) > 2:
                penalty_count += 1
            if ats_score < 0.8:
                penalty_count += 1
            if impact_count < 2:
                penalty_count += 1
            if len(skills_to_improve) <= 5 and penalty_count == 0:
                score = max(score, 85)
            similarity_score = max(0, min(100, int(score)))

            # Dashboard tips
            ats_tip = None
            contact_tip = None
            summary_tip = None
            if 'contact' in missing_sections:
                contact_tip = "We did not find an address in your resume. Add your address for location validation."
            if ats_score < 0.8:
                ats_tip = "Your resume may not be fully ATS compatible. Ensure all key info is present and clearly labeled."
            if 'summary' not in resume_text.lower():
                summary_tip = "No summary section found. Add a summary to highlight your qualifications."

            session['result'] = {
                'similarity': f"{similarity_score}",
                'suggestions': suggestions,
                'skills_to_improve': skills_to_improve,
                'ats_tip': ats_tip,
                'contact_tip': contact_tip,
                'summary_tip': summary_tip
            }
            return redirect(url_for('results'))
    return render_template('index.html', result=None)

@app.route('/results')
def results():
    result = session.get('result', None)
    return render_template('results.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
