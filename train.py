# train.py
import pandas as pd
import nltk
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from preprocess import clean_text

# Make sure NLTK data is available
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# --- KEY CHANGE #1: Updated File Path ---
# Using r"..." (a raw string) is the best way to handle Windows file paths.
file_path = r"C:\Users\kisho\Desktop\ML-main\Suicide_Detection.csv"
df = pd.read_csv(file_path)

print("✅ New dataset loaded successfully!")

# --- KEY CHANGE #2: Updated Column Names ---
# These now match the columns in Suicide_Detection.csv
text_col = "text"
label_col = "class"

# The rest of the script is the same
if text_col not in df.columns or label_col not in df.columns:
    raise ValueError(f"Ensure your CSV has '{text_col}' and '{label_col}' columns.")

print(f"📝 Using '{text_col}' as text and '{label_col}' as label.")

df = df[[text_col, label_col]].dropna()
df = df.drop_duplicates() # Good practice for new datasets

# Preprocess text
df["clean"] = df[text_col].astype(str).apply(clean_text)

# Features and labels
X = df["clean"]
y = df[label_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF vectorization with N-grams
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Logistic Regression Model
# Using class_weight is still a good safety measure, even on a balanced dataset
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_tfidf, y_train)

# Evaluation
y_pred = model.predict(X_test_tfidf)
print("\n🔎 Classification Report:")
print(classification_report(y_test, y_pred))
print("✅ Accuracy:", accuracy_score(y_test, y_pred))

# Save the trained model, vectorizer, AND class names
joblib.dump({
    "model": model,
    "vectorizer": vectorizer,
    "classes": model.classes_
}, "mental_health_model.pkl")

print("\n✅ New, more powerful model saved as 'mental_health_model.pkl'")