import io
import json
import os
import re
import joblib
import time
from datetime import timedelta
from collections import defaultdict, Counter
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.ensemble import VotingClassifier

# === CONFIG ===
time_tracking = {}
overall_start_time = time.time()


def _tokenize_to_words(text: str):
	"""Lowercase and split into alphanumeric tokens."""
	return re.findall(r"\b\w+\b", (text or "").lower())


def _extract_words_from_ocr_json(data: dict):
	"""
	Fallback extractor if a file is OCR-JSON (pages/words/lines) and does not
	contain a precomputed "Words" array.
	- Accepts format like produced by ocr_json.py (pages -> words/lines with text)
	- Returns a tokenized word list
	"""
	words = []
	try:
		pages = data.get("pages", [])
		for page in pages:
			# Prefer words if available
			for w in page.get("words", []):
				words.extend(_tokenize_to_words(w.get("text", "")))
			# Also add line texts (helps recall)
			for ln in page.get("lines", []):
				words.extend(_tokenize_to_words(ln.get("text", "")))
	except Exception:
		pass
	# As a final fallback, try a top-level text field if present
	if not words and isinstance(data.get("text"), str):
		words = _tokenize_to_words(data.get("text", ""))
	return words


# Ask for folder containing subfolders with categories
base_folder = input("Enter path to base folder (containing category subfolders): ").strip()
save_folder = os.path.join(base_folder, "B")
os.makedirs(save_folder, exist_ok=True)
MODEL_PATH = os.path.join(save_folder, "best_model.pkl")

# === Step 1: Load documents from JSON (OCR already done) ===
file_processing_start = time.time()
all_docs = []

for category in os.listdir(base_folder):
	category_path = os.path.join(base_folder, category)
	if not os.path.isdir(category_path):
		continue

	for doc_file in os.listdir(category_path):
		if not doc_file.lower().endswith(".json"):
			continue

		file_path = os.path.join(category_path, doc_file)
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				data = json.load(f)

			# Prefer preprocessed Words array if present
			words = None
			if isinstance(data, dict) and "Words" in data and isinstance(data["Words"], list):
				words = data["Words"]
			else:
				# Fallback: derive from OCR-JSON (pages/words/lines)
				words = _extract_words_from_ocr_json(data)

			if words:
				doc_id = data.get("DocumentID", os.path.splitext(doc_file)[0]) if isinstance(data, dict) else os.path.splitext(doc_file)[0]
				# Prefer JSON "Category" if present, else folder name
				category_name = data.get("Category", category) if isinstance(data, dict) else category

				all_docs.append({
					"DocumentID": doc_id,
					"Words": words,
					"Category": category_name
				})
				print(f" - Loaded: {doc_file} ({category_name}) - Words: {len(words)}")
			else:
				print(f" - Skipped {doc_file}: No usable words found")

		except Exception as e:
			print(f" - Failed to process {doc_file}: {e}")
			continue

file_processing_time = time.time() - file_processing_start
time_tracking['file_processing'] = file_processing_time
print(f"\nFile processing completed in: {timedelta(seconds=file_processing_time)}")

# === Step 2: Prepare data ===
X = [" ".join(doc["Words"]) for doc in all_docs]
y = [doc["Category"] for doc in all_docs]

# Debug info
print(f"\n=== DEBUG INFO ===")
print(f"Total documents: {len(X)}")
print(f"Unique categories: {set(y)}")
print(f"Category distribution:")
for category in set(y):
	count = y.count(category)
	print(f"  {category}: {count} documents")

def balanced_train_test_split(X, y, test_size=0.3, random_state=42):
	"""Split data while forcing singleton classes into the train set.
	Remaining classes (>=2 samples) are split with stratification.
	Falls back to a simple split if stratified split is not possible.
	"""
	by_class = defaultdict(list)
	for i, label in enumerate(y):
		by_class[label].append(i)

	singles = [i for lbl, idxs in by_class.items() if len(idxs) == 1 for i in idxs]
	rest = [i for i in range(len(y)) if i not in set(singles)]

	# If no rest or too small, simple split without stratify
	if len(rest) < 2:
		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=None
		)
		return X_train, X_test, y_train, y_test

	X_rest = [X[i] for i in rest]
	y_rest = [y[i] for i in rest]
	# Stratified split on classes with >= 2 samples
	try:
		X_rest_tr, X_rest_te, y_rest_tr, y_rest_te = train_test_split(
			X_rest, y_rest, test_size=test_size, random_state=random_state, stratify=y_rest
		)
	except Exception:
		# Fallback: non-stratified
		X_rest_tr, X_rest_te, y_rest_tr, y_rest_te = train_test_split(
			X_rest, y_rest, test_size=test_size, random_state=random_state, stratify=None
		)

	# Add all singletons to train
	X_singles = [X[i] for i in singles]
	y_singles = [y[i] for i in singles]

	X_train = X_rest_tr + X_singles
	y_train = y_rest_tr + y_singles
	X_test = X_rest_te
	y_test = y_rest_te
	return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = balanced_train_test_split(X, y, test_size=0.3, random_state=42)

print(f"\nPrepared {len(X_train)} training and {len(X_test)} testing documents.")

# === Step 3: Define models (FIXED VERSIONS) ===
vectorizer_params = dict(
	lowercase=True,
	stop_words="english",
	max_features=5000,  # Reduced for small dataset
	min_df=1,  # Reduced to 1 for small dataset
	max_df=0.9,
	ngram_range=(1, 2),
)

min_class_count = min(Counter(y_train).values()) if y_train else 0
calibration_allowed = min_class_count >= 2

if calibration_allowed:
	cv_cal = max(2, min(3, min_class_count))
	print(f"Calibration enabled with {cv_cal}-fold CV (min class count in train: {min_class_count}).")

	lr = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", CalibratedClassifierCV(
			LogisticRegression(
				solver="liblinear", penalty="l2", C=1.0, max_iter=1000
			),
			method="isotonic", cv=cv_cal
		)),
	])

	cnb = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", ComplementNB()),
	])

	svm_base = LinearSVC(C=1.0, max_iter=1000, random_state=42)
	svm = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", CalibratedClassifierCV(svm_base, method="sigmoid", cv=cv_cal))
	])

	ensemble = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", VotingClassifier(
			estimators=[
				("lr", LogisticRegression(solver="liblinear", C=1.0, max_iter=1000)),
				("cnb", ComplementNB()),
				("svm", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=1000), method="sigmoid", cv=cv_cal))
			],
			voting="soft"
		)),
	])
else:
	print("Calibration disabled (some classes have <2 samples in train). Using uncalibrated models and hard voting.")

	lr = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", LogisticRegression(solver="liblinear", C=1.0, max_iter=1000)),
	])

	cnb = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", ComplementNB()),
	])

	svm = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", LinearSVC(C=1.0, max_iter=1000, random_state=42)),
	])

	ensemble = Pipeline([
		("vectorizer", TfidfVectorizer(**vectorizer_params)),
		("classifier", VotingClassifier(
			estimators=[
				("lr", LogisticRegression(solver="liblinear", C=1.0, max_iter=1000)),
				("cnb", ComplementNB()),
				("svm", LinearSVC(C=1.0, max_iter=1000, random_state=42))
			],
			voting="hard"
		)),
	])

candidates = {
	"Logistic Regression": lr,
	"Complement NB": cnb,
	"Linear SVM": svm,
	"Ensemble (LR+NB+SVM)": ensemble
}

# === Step 4: Train models and evaluate ===
results = []
model_training_times = {}

print("\n=== Model Training ===")
for name, model in candidates.items():
	print(f"Training {name}...")
	start_time = time.time()
	try:
		model.fit(X_train, y_train)
		training_time = time.time() - start_time
		model_training_times[name] = training_time
		print(f"  ✓ {name} trained in: {timedelta(seconds=training_time)}")

		y_pred = model.predict(X_test)
		f1 = f1_score(y_test, y_pred, average="weighted")
		results.append((name, model, f1))
        
		# Show detailed results for each model
		print(f"  Test F1-score: {f1:.4f}")
        
	except Exception as e:
		print(f"  ✗ ERROR training {name}: {e}")
		continue

if not results:
	print("All models failed to train!")
	exit(1)

# === Step 5: Select best model ===
results.sort(key=lambda x: x[2], reverse=True)
best_name, best_model, best_score = results[0]

print("\n" + "="*50)
print("=== FINAL MODEL SELECTION RESULTS ===")
print("="*50)
print("Models ranked by weighted F1-score:")
for i, (name, model, score) in enumerate(results, 1):
	print(f"{i}. {name}: F1-score = {score:.4f}")

print(f"\n🏆 Selected best model: {best_name} with F1-score: {best_score:.4f}")

# Show detailed classification report for best model
print(f"\n=== Detailed Results for {best_name} ===")
y_pred_best = best_model.predict(X_test)
print(classification_report(y_test, y_pred_best))

# Save best model locally
with open(MODEL_PATH, "wb") as f:
	joblib.dump(best_model, f)
print(f"\n💾 Best model saved to: {MODEL_PATH}")

# === Step 6: Time summary ===
overall_time = time.time() - overall_start_time
time_tracking['overall_processing'] = overall_time

print("\n=== TIME SUMMARY ===")
print(f"Total processing time: {timedelta(seconds=overall_time)}")
if 'ocr_processing' in time_tracking:
	print(f"OCR processing: {timedelta(seconds=time_tracking['ocr_processing'])}")
print(f"File processing: {timedelta(seconds=time_tracking['file_processing'])}")
print("\nModel training times:")
for model_name, training_time in model_training_times.items():
	print(f"  {model_name}: {timedelta(seconds=training_time)}")

print(f"\n📊 Dataset Summary:")
print(f"  Total documents: {len(X)}")
print(f"  Categories: {set(y)}")
print(f"  Training set: {len(X_train)} documents")
print(f"  Test set: {len(X_test)} documents")

