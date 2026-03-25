# SMS Spam Classifier Repository

Acest repository conține codul pentru clasificarea mesajelor SMS în *Spam* sau *Ham* utilizând tehnici de Machine Learning.

## Structura Proiectului

- `src/dataset.py`: script ce conține logica de încărcare a datelor `SMSSpamCollection`, curățarea textelor (NLP regex), și extragerea feature-urilor utilizând `TfidfVectorizer`.
- `src/models.py`: script ce conține funcțiile de definire a modelelor (LinearSVC și un Multi-Layer Perceptron în TensorFlow/Keras).
- `src/train_evaluate.py`: punctul principal de intrare al aplicației. Acest script va antrena modelele în secvență, le va evalua pe datele de test furnizând metrice detaliate (Accuracy, Precision, Recall, F1-score) și va expune o serie de vizualizări.
- `colocviu (1).ipynb`: versiunea originală de tip Jupyter Notebook a dezvoltării, utilă pentru analiză vizuală și rapidă a pașilor.
- `requirements.txt`: bibliotecile necesare pentru rularea proiectului.

## Instrucțiuni de rulare

1. **Instalarea dependințelor:**
   Recomandăm crearea unui mediu virtual, după care rulați comanda:
   ```bash
   pip install -r requirements.txt
   ```

2. **Fișierul cu date:**
   Asigurați-vă că aveți fișierul de date original `SMSSpamCollection` în rădăcina proiectului sau în folderul `src` pentru a putea fi găsit în momentul execuției.

3. **Train & Evaluate:**
   Pentru a antrena modelele și a afișa graficele și metricile, rulați:
   ```bash
   python src/train_evaluate.py
   ```
