import os
import json
import re
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import Counter
import csv
import numpy as np

class DocumentClassifierTester:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Document Classifier Tester")
        self.root.geometry("600x400")
        
        self.model_path = ""
        self.test_folder = ""
        
        self.setup_ui()
    
    def setup_ui(self):
        # Title
        title_label = tk.Label(self.root, text="Document Classification Tester", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=20)
        
        # Model selection
        model_frame = tk.Frame(self.root)
        model_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(model_frame, text="1. Select Trained Model:", font=("Arial", 12)).pack(anchor="w")
        
        model_btn = tk.Button(model_frame, text="Browse Model File (.pkl)", 
                             command=self.select_model, bg="#4CAF50", fg="white")
        model_btn.pack(pady=5, fill="x")
        
        self.model_label = tk.Label(model_frame, text="No model selected", fg="gray")
        self.model_label.pack(anchor="w")
        
        # Test folder selection
        folder_frame = tk.Frame(self.root)
        folder_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(folder_frame, text="2. Select Test Folder:", font=("Arial", 12)).pack(anchor="w")
        
        folder_btn = tk.Button(folder_frame, text="Browse Test Folder", 
                              command=self.select_test_folder, bg="#2196F3", fg="white")
        folder_btn.pack(pady=5, fill="x")
        
        self.folder_label = tk.Label(folder_frame, text="No folder selected", fg="gray")
        self.folder_label.pack(anchor="w")
        
        # Run button
        self.run_btn = tk.Button(self.root, text="Run Classification", 
                                command=self.run_classification, 
                                bg="#FF9800", fg="white", font=("Arial", 12),
                                state="disabled")
        self.run_btn.pack(pady=20)
        
        # Results area
        results_frame = tk.Frame(self.root)
        results_frame.pack(pady=10, padx=20, fill="both", expand=True)
        
        tk.Label(results_frame, text="Results:", font=("Arial", 12)).pack(anchor="w")
        
        self.results_text = tk.Text(results_frame, height=10, wrap="word")
        scrollbar = tk.Scrollbar(results_frame, command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        self.results_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    # --- helpers to match training tokenization/JSON fallback ---
    def _tokenize_to_words(self, text: str):
        return re.findall(r"\b\w+\b", (text or "").lower())

    def _extract_words_from_ocr_json(self, data: dict):
        words = []
        try:
            pages = data.get("pages", []) if isinstance(data, dict) else []
            for page in pages:
                for w in page.get("words", []):
                    words.extend(self._tokenize_to_words(w.get("text", "")))
                for ln in page.get("lines", []):
                    words.extend(self._tokenize_to_words(ln.get("text", "")))
        except Exception:
            pass
        if not words and isinstance(data, dict) and isinstance(data.get("text"), str):
            words = self._tokenize_to_words(data.get("text", ""))
        return words
    
    def select_model(self):
        file_path = filedialog.askopenfilename(
            title="Select Trained Model",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")]
        )
        if file_path:
            self.model_path = file_path
            self.model_label.config(text=os.path.basename(file_path), fg="green")
            self.check_ready()
    
    def select_test_folder(self):
        folder_path = filedialog.askdirectory(title="Select Test Folder")
        if folder_path:
            self.test_folder = folder_path
            self.folder_label.config(text=folder_path, fg="green")
            self.check_ready()
    
    def check_ready(self):
        if self.model_path and self.test_folder:
            self.run_btn.config(state="normal")
        else:
            self.run_btn.config(state="disabled")
    
    def log_message(self, message):
        self.results_text.insert("end", message + "\n")
        self.results_text.see("end")
        self.root.update()
    
    def run_classification(self):
        try:
            self.results_text.delete(1.0, "end")
            self.log_message("🚀 Starting classification...")
            
            # Load model
            self.log_message("📦 Loading model...")
            model = joblib.load(self.model_path)
            self.log_message(f"✅ Model loaded: {type(model).__name__}")
            
            # Find JSON files
            json_files = []
            for root, dirs, files in os.walk(self.test_folder):
                for file in files:
                    if file.endswith('.json'):
                        json_files.append(os.path.join(root, file))
            
            if not json_files:
                self.log_message("❌ No JSON files found in the selected folder!")
                return
            
            self.log_message(f"📁 Found {len(json_files)} JSON files")
            
            # Process files
            predictions = []
            failed_files = []
            
            for i, json_file in enumerate(json_files, 1):
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Prefer preprocessed Words; else derive from OCR-JSON
                    if isinstance(data, dict) and "Words" in data and isinstance(data["Words"], list):
                        words = data["Words"]
                    else:
                        words = self._extract_words_from_ocr_json(data)

                    if not words:
                        failed_files.append(json_file)
                        self.log_message(f"❌ {os.path.basename(json_file)}: No usable words (no 'Words' and OCR-JSON empty)")
                        continue

                    text = " ".join(words)

                    # Predict class
                    prediction = model.predict([text])[0]

                    # Confidence with graceful fallbacks
                    confidence = None
                    try:
                        if hasattr(model, "predict_proba"):
                            proba = model.predict_proba([text])[0]
                            confidence = float(np.max(proba))
                        elif hasattr(model, "decision_function"):
                            scores = model.decision_function([text])
                            scores = np.atleast_2d(scores)
                            # Softmax to pseudo-probabilities
                            e = np.exp(scores - scores.max(axis=1, keepdims=True))
                            softmax = e / e.sum(axis=1, keepdims=True)
                            confidence = float(softmax.max())
                    except Exception:
                        confidence = None

                    original_category = data.get("Category", "Unknown") if isinstance(data, dict) else "Unknown"

                    predictions.append({
                        'file': os.path.basename(json_file),
                        'path': json_file,
                        'predicted_category': prediction,
                        'confidence': round(confidence, 4) if isinstance(confidence, (float, int)) else "",
                        'original_category': original_category,
                        'word_count': len(words)
                    })

                    status = "✓" if prediction == original_category and original_category != "Unknown" else "→"
                    if isinstance(confidence, (float, int)):
                        self.log_message(f"{status} [{i}/{len(json_files)}] {os.path.basename(json_file)} → {prediction} ({confidence:.1%})")
                    else:
                        self.log_message(f"{status} [{i}/{len(json_files)}] {os.path.basename(json_file)} → {prediction}")
                        
                except Exception as e:
                    failed_files.append(json_file)
                    self.log_message(f"❌ {os.path.basename(json_file)}: Error - {str(e)}")
            
            # Summary
            self.log_message("\n" + "="*50)
            self.log_message("📊 CLASSIFICATION SUMMARY")
            self.log_message("="*50)
            self.log_message(f"✅ Successful: {len(predictions)} files")
            self.log_message(f"❌ Failed: {len(failed_files)} files")
            
            if predictions:
                # Category distribution
                categories = [p['predicted_category'] for p in predictions]
                category_counts = Counter(categories)
                
                self.log_message("\n📈 Predicted Categories:")
                for category, count in category_counts.most_common():
                    self.log_message(f"  {category}: {count} files")
                
                # Accuracy calculation
                known_categories = [p for p in predictions if p['original_category'] != "Unknown"]
                if known_categories:
                    correct = sum(1 for p in known_categories if p['predicted_category'] == p['original_category'])
                    accuracy = correct / len(known_categories)
                    self.log_message(f"\n🎯 Accuracy: {accuracy:.1%} ({correct}/{len(known_categories)} correct)")
                
                # Save results
                output_file = filedialog.asksaveasfilename(
                    title="Save predictions as CSV",
                    defaultextension=".csv",
                    filetypes=[("CSV files", "*.csv")]
                )
                
                if output_file:
                    with open(output_file, 'w', newline='', encoding='utf-8') as f:
                        fieldnames = ['file', 'path', 'predicted_category', 'confidence', 'original_category', 'word_count']
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(predictions)
                    self.log_message(f"💾 Predictions saved to: {output_file}")
            
            self.log_message("\n✅ Classification complete!")
            
        except Exception as e:
            self.log_message(f"❌ Error during classification: {str(e)}")
    
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = DocumentClassifierTester()
    app.run()