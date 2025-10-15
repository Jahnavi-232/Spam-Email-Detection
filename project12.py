# 📦 Install dependencies if not installed
# pip install pandas scikit-learn

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import string

# 1️⃣ Load the dataset
# If dataset is in same folder as this script:
data = pd.read_csv(r"C:\Users\KOMMAKA JAHNAVI\Downloads\smsspamcollection\SMSSpamCollection", sep="\t", names=["label", "message"])

# If dataset is in Downloads folder, use:
# data = pd.read_csv(r"C:\Users\KOMMAKA JAHNAVI\Downloads\smsspamcollection\SMSSpamCollection",
#                    sep="\t", names=["label", "message"])

# 2️⃣ Preprocess the text
def clean_text(text):
    text = text.lower()  # Lowercase
    text = "".join([ch for ch in text if ch not in string.punctuation])  # Remove punctuation
    return text

data["message"] = data["message"].apply(clean_text)

# Convert labels to binary (ham=0, spam=1)
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# 3️⃣ Vectorize text (TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(data["message"])
y = data["label"]

# 4️⃣ Split data into training & testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5️⃣ Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# 6️⃣ Evaluate on test set
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# 7️⃣ Prediction function
def predict_message(msg):
    msg_clean = clean_text(msg)
    msg_vec = vectorizer.transform([msg_clean])
    pred = model.predict(msg_vec)[0]
    return "SPAM" if pred == 1 else "HAM (Not Spam)"

# 8️⃣ Example predictions
print("\n💬 Test Predictions:")
print("Message: 'Congratulations! You won a free ticket!' →", predict_message("Congratulations! You won a free ticket!"))
print("Message: 'Hey, are we still meeting later?' →", predict_message("Hey, are we still meeting later?"))

# 9️⃣ Filter spam and ham
spam_messages = data[data["label"] == 1]   # Only spam
ham_messages = data[data["label"] == 0]    # Only ham

print("\n📌 Total Messages:", len(data))
print("📌 Spam Messages:", len(spam_messages))
print("📌 Ham Messages:", len(ham_messages))

# 🔹 Save ham-only dataset
ham_messages.to_csv("ham_only.csv", index=False)
print("\n✅ Ham-only messages saved to ham_only.csv")

# 🔹 Save spam-only dataset (optional)
spam_messages.to_csv("spam_only.csv", index=False)
print("✅ Spam-only messages saved to spam_only.csv")
