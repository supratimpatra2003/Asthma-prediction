# 🫁 Asthma Prediction – Streamlit App (VS Code Ready)

A complete, **error-free** starter you can run locally in VS Code and deploy with Streamlit.

## 1) What you get

```
asthma_pred_app/
├─ app.py                     # Streamlit web app
├─ manage.py                  # Train/Evaluate CLI
├─ requirements.txt           
├─ data/
│  └─ asthma_dataset.csv      # Your dataset (copied in)
├─ models/
│  ├─ model_pipeline.pkl      # ⬅️ Trained model (created for you)
│  └─ metrics.json
└─ assets/
   ├─ result_negative.png     # For "no asthma" type result
   └─ result_positive.png     # For "likely asthma" result
```

## 2) Set up (Windows/Mac/Linux)

1. **Install Python 3.10+** (from python.org) if you don't have it.
2. **Open VS Code** → open the folder `asthma_pred_app`.
3. Open a **Terminal** in VS Code.
4. (Recommended) Create a virtual environment:
   - Windows:
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 3) Retrain or Re-evaluate (optional)

Train again on your dataset:
```bash
python manage.py train
```
Show saved metrics:
```bash
python manage.py evaluate
```

> The `model_pipeline.pkl` includes preprocessing (scaling + one-hot encoding) and the logistic regression classifier, so deployment is simple.

## 4) Run the app (local)

```bash
streamlit run app.py
```

This opens a browser. **Enter patient details** → click **Test** → you will see an image + colored message like the screenshot you shared, and the **probability** (%).

## 5) Deploy on Streamlit Cloud

1. Push this folder to a **GitHub** repo.
2. On https://share.streamlit.io (Streamlit Community Cloud), connect your repo.
3. Set the **entrypoint** as `app.py` and **Python version** to 3.10+.
4. In **Advanced Settings**, add:
   - `requirements.txt` (auto-detected)
5. Deploy.

## 6) Common VS Code issues & fixes

- **`ModuleNotFoundError`** → You forgot to activate the virtual env or install requirements. Activate `.venv`, then run `pip install -r requirements.txt`.
- **Streamlit page not opening** → Check the terminal for a local URL; copy it to the browser. Also make sure no firewall blocks it.
- **Training too slow** → This dataset is medium-sized. The provided logistic regression is fast and robust. You can swap to `RandomForestClassifier` inside `manage.py` if you want.

## 7) Notes

- This app is for **education** only, **not medical advice**.
- If you change column names or add/remove columns, re-run `python manage.py train` so the pipeline matches.

Enjoy building! 🚀
