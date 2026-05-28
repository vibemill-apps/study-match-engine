import sqlite3
import os
from flask import Flask, render_template, request, jsonify, session
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'replace-me-in-production')

DATABASE = 'study_engine.db'

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS techniques (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT,
            tags TEXT,
            explanation_template TEXT
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            technique_id INTEGER,
            rating INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # seed data if empty
    if c.execute('SELECT COUNT(*) FROM techniques').fetchone()[0] == 0:
        seed_data = [
            ('Spaced Repetition', 'Review material at increasing intervals to strengthen long-term memory.', 'active_recall,memory,repetition,scheduled', 'You might like Spaced Repetition because you want to retain information long-term'),
            ('Active Recall', 'Test yourself on the material without looking at notes.', 'self_testing,retrieval,memory,active', 'You might like Active Recall because you learn by retrieving information'),
            ('Feynman Technique', 'Explain a concept in simple language as if teaching a child.', 'explanation,simplification,teaching,conceptual', 'You might like the Feynman Technique because you learn by simplifying and explaining'),
            ('Pomodoro Technique', 'Work in focused 25-minute intervals with short breaks.', 'time_management,focus,breaks,productivity', 'You might like Pomodoro Technique because you need structured focus sessions'),
            ('Interleaving', 'Mix different topics or types of problems in one study session.', 'variety,mixing,cross_topic,connections', 'You might like Interleaving because you want to make connections across topics'),
            ('Elaboration', 'Connect new information to what you already know with detailed explanations.', 'connections, elaboration, prior_knowledge, deep', 'You might like Elaboration because you learn by connecting new ideas'),
            ('Dual Coding', 'Combine verbal and visual information (diagrams, mind maps).', 'visual,nverbal,multiple_formats,diagrams', 'You might like Dual Coding because you benefit from both visual and verbal learning'),
            ('Self-Explanation', 'Pause and explain steps or concepts aloud while studying.', 'reflection,monitoring,metacognition,aloud', 'You might like Self-Explanation because you reflect on your understanding'),
            ('Retrieval Practice', 'Practice pulling information from memory without cues.', 'free_recall,testing,memory_strengthening,no_cues', 'You might like Retrieval Practice because you need to strengthen recall'),
            ('Blurting', 'Write everything you remember about a topic without notes.', 'dump,recall,free_memory,comprehensive', 'You might like Blurting because you like to dump everything you know first')
        ]
        c.executemany('INSERT INTO techniques (name, description, tags, explanation_template) VALUES (?,?,?,?)', seed_data)
        conn.commit()
    conn.close()

init_db()

def get_techniques():
    conn = get_db()
    techs = conn.execute('SELECT * FROM techniques').fetchall()
    conn.close()
    return techs

def get_session_id():
    if 'session_id' not in session:
        session['session_id'] = os.urandom(16).hex()
    return session['session_id']

def compute_recommendations(user_tags, top_n=10):
    """
    TF-IDF based cosine similarity. User_tags is a string of tags (comma separated).
    Returns list of dicts with technique, score, explanation.
    """
    techniques = get_techniques()
    if not techniques:
        return []
    
    # Build corpus: tags from each technique + the user tags as last doc
    tech_texts = [t['tags'] for t in techniques]
    # Add user input as the query document
    query_text = user_tags if user_tags else ''
    all_texts = tech_texts + [query_text]
    
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform(all_texts)
    except Exception:
        # fallback
        return []
    
    query_vector = tfidf_matrix[-1]  # last row
    sims = cosine_similarity(query_vector, tfidf_matrix[:-1]).flatten()
    
    # sort by similarity
    indices = np.argsort(-sims)
    
    results = []
    for i in indices[:top_n]:
        tech = techniques[i]
        score = round(float(sims[i]), 3)
        explanation = tech['explanation_template']
        # Add user's specific tags to explanation if possible
        results.append({
            'id': tech['id'],
            'name': tech['name'],
            'description': tech['description'],
            'tags': tech['tags'],
            'score': score,
            'explanation': explanation
        })
    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    # Get user input: can be tags or free text
    user_input = request.form.get('user_input', '')
    user_tags = request.form.get('user_tags', '')
    # Combine
    combined_tags = user_tags + ',' + user_input if user_tags and user_input else user_tags or user_input
    
    if not combined_tags:
        # Return top 5 by some default (popularity/random)
        techniques = get_techniques()
        results = []
        for t in techniques[:5]:
            results.append({
                'id': t['id'],
                'name': t['name'],
                'description': t['description'],
                'tags': t['tags'],
                'score': 1.0,
                'explanation': t['explanation_template']
            })
    else:
        results = compute_recommendations(combined_tags)
    
    return jsonify(results)

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    technique_id = data.get('technique_id')
    rating = data.get('rating')  # 1 (thumbs up) or -1 (thumbs down)
    session_id = get_session_id()
    if technique_id and rating in [1, -1]:
        conn = get_db()
        conn.execute('INSERT INTO feedback (session_id, technique_id, rating) VALUES (?,?,?)',
                     (session_id, technique_id, rating))
        conn.commit()
        conn.close()
        return jsonify({'status': 'ok'})
    return jsonify({'status': 'error'}), 400

# optional: LLM explanation if key present
def llm_explain(technique_name, user_tags):
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        return None
    try:
        import openai
        openai.api_key = api_key
        prompt = f"Explain in one sentence why a student who is interested in {user_tags} should try the study technique '{technique_name}'."
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None

if __name__ == '__main__':
    app.run(debug=True, port=5000)
# idk
# trying
# not sure why
