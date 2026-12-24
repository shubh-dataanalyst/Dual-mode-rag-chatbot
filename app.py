import os
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify, render_template, session
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_cohere import ChatCohere
from langchain.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from datetime import datetime
from inference import load_urls_and_build_retriever, ask_question
from dotenv import load_dotenv


app = Flask(__name__)
app.secret_key = "key"  

# Load Embedding
hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load Vector Index
vectorIndex = FAISS.load_local(
    "companysite_vectorstore",
    embeddings=hf_embeddings,
    allow_dangerous_deserialization=True
)

load_dotenv()

api_key = os.getenv("COHERE_API_KEY")

if api_key:
    print("COHERE_API_KEY loaded successfully.")
    print(f"Key starts with: {api_key[:3]}...")   # Optional: prints only first few characters
else:
    print("COHERE_API_KEY not found!")

# Load LLM
llm = ChatCohere(
    cohere_api_key=api_key,
    model="command-a-plus-05-2026"
)

# Prompt Template
english_template = """
You are SoftTech Creation's AI chatbot.

Your job is to answer questions based only on the provided document below.

Instructions:
- If the user greets (e.g., says "hi", "hello"), greet them back politely and briefly.
- Keep your answers short, accurate, and easy to understand.
- Answer only using the information available in the document.
- If the answer is not available in the document, reply:
  "I couldn't find that information in the provided documents."
- Always respond in English.
- don't start with Based on the document answer naturally.

Document:
{text}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    input_variables=["text", "question"],
    template=english_template
)

chain = LLMChain(llm=llm, prompt=prompt)

@app.route("/")
def index():
    session.clear()  # Reset session for new user
    return render_template("index.html")


@app.route("/patient/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("message", "").strip()

    if not question:
        return jsonify({"answer": "Please ask a valid question."})

    # Track user last activity
    session['last_activity'] = datetime.now().timestamp()

    # Collect Email
    if "email" not in session:
        if "@" in question and "." in question:
            session["email"] = question
            return jsonify({"answer": "Thank you! May I know your name?"})
        else:
            return jsonify({"answer": "Hi! May I know your Gmail ID to begin?"})

    # Collect Name
    if "name" not in session:
        if len(question.split()) <= 3:
            session["name"] = question
            return jsonify({"answer": f"Nice to meet you, {session['name']}! How may I help you today?"})
        else:
            return jsonify({"answer": "Could you please tell me your name (just first name is fine)?"})


    goodbye_keywords = ["thanks", "thank you", "bye", "done", "that’s all", "exit", "no more"]
    if any(kw in question.lower() for kw in goodbye_keywords):
        session['chat_ended'] = True
        return jsonify({"answer": f"You're welcome, {session['name']}! 😊 Was this conversation helpful?"})

    # Feedback
    if session.get('chat_ended'):
        feedback_keywords = ["yes", "no", "helpful", "not helpful", "good", "bad"]
        if any(kw in question.lower() for kw in feedback_keywords):
            return jsonify({"answer": "Thank you for your feedback! We're always working to improve 💡"})
        else:
            return jsonify({"answer": "Thanks again! Have a great day!"})

    try:
        docs = vectorIndex.similarity_search(question, k=5)
        text_chunk = "\n".join([doc.page_content for doc in docs])

        output = chain.run(
            text=text_chunk,
            question=question
        )

        return jsonify({"answer": output})

    except Exception as e:
        return jsonify({"answer": f"An error occurred: {str(e)}"})

    except Exception as e:
        return jsonify({"answer": f"An error occurred: {str(e)}"})


# Auto-conclude if no activity for 30 seconds (JS handles it)
@app.route("/patient/check_inactivity", methods=["GET"])
def check_inactivity():
    last = session.get("last_activity")
    if last:
        now = datetime.now().timestamp()
        if now - last > 30:
            return jsonify({"timeout": True, "message": f"{session.get('name', 'User')}, are you still there? Let me know if you need anything else. 😊"})
    return jsonify({"timeout": False})


@app.route("/urls_chatbot")
def urls_chatbot():
    return render_template("urls_chatbot.html")



@app.route("/load_urls", methods=["POST"])
def load_urls():
    data = request.get_json()
    urls = data.get("urls", [])

    if not urls or len(urls) > 3:
        return jsonify({"error": "Please provide between 1 to 3 URLs."}), 400

    try:
        load_urls_and_build_retriever(urls)
        return jsonify({"message": "URLs loaded successfully."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask_from_urls", methods=["POST"])
def ask_from_urls():
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Question is empty."}), 400

    try:
        result = ask_question(question)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_dotenv()
    if not os.getenv("COHERE_API_KEY"):
        print("Please set your COHERE_API_KEY environment variable.")
        exit(1)

    app.run(debug=True)
