# PoshakFit AI — Clothing Size Predictor for Pakistani Brands

PoshakFit AI is a production-ready, memory-safe, and end-to-end size recommendation system tailored specifically to Pakistani apparel sizing standards. It incorporates physiological size modeling and brand-specific sizing offsets (since certain brands run small or large relative to standard sizing charts).

The entire system is designed to run and deploy on **100% free infrastructure**:
- **Training**: Google Colab (Free CPU runtime)
- **Model Registry**: Hugging Face Hub (Free public model repository)
- **API Backend**: Render.com Free Tier (512MB RAM python web service)
- **Web App Frontend**: Streamlit Community Cloud (Free hosting and domain)
- **Storage/Analytics**: SQLite database (`data/analytics.db`)

---

## Brand Size Offsets
Apparel sizing varies across Pakistani brands. PoshakFit AI maps body measurements to a standard physiological baseline, then shifts sizes dynamically using the following offsets:
- **Sapphire**: -1 offset (runs small, i.e., user requires a larger label)
- **Khaadi**: 0 offset (true to size)
- **Limelight**: -1 offset (runs small)
- **Ethnic**: 0 offset (true to size)
- **Zellbury**: +1 offset (runs large, i.e., user requires a smaller label)
- **Gul Ahmed**: +1 offset (runs large)

---

## Local Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Install Dependencies
Clone the repository and install the dependencies locally:
```bash
pip install -r requirements.txt
```

### 3. Setup Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Fill in your credentials:
- `HF_TOKEN`: Hugging Face API token with Write permission.
- `HF_REPO_ID`: Your Hugging Face repository path (e.g. `your-username/poshakfit-model`).
- `API_URL`: Local URL `http://127.0.0.1:8000` (for testing) or production Render URL.

---

## Project Pipeline Execution

### Step 1: Generate Sizing Dataset
Create exactly 6,000 synthetic customer measurement profiles utilizing physiological and brand offset formulas:
```bash
python data/generate_dataset.py
```
This writes `clothing_sizes.csv` directly into the `data/` directory.

### Step 2: Train Model
Train a Random Forest classifier using GridSearchCV (cv=3) for CPU efficiency:
```bash
python models/train_model.py
```
This validates and exports `model.joblib`, `encoder.joblib`, and `scaler.joblib` in the `models/` directory.

### Step 3: Push Model to Hugging Face
Upload your trained model and preprocessing steps to the free HF Model Hub:
```bash
python models/push_to_hub.py
```

### Step 4: Run API Backend (FastAPI)
Run the server locally on port 8000:
```bash
uvicorn api.main:app --reload
```
- Interactive Docs: http://127.0.0.1:8000/docs
- Health Status: http://127.0.0.1:8000/api/v1/health

### Step 5: Run Web App Frontend (Streamlit)
Launch the web interface locally:
```bash
streamlit run frontend/app.py
```

---

## Free Cloud Deployment Steps

### 1. Hugging Face Hub (Model Registry)
- Create a free account at [huggingface.co](https://huggingface.co).
- Navigate to **Settings > Access Tokens** and create a token with **Write** permission.
- Create a new public Model Repository (or let `push_to_hub.py` generate it automatically using your Write token).

### 2. Render.com (API Backend)
- Create a free account at [Render.com](https://render.com).
- Connect your GitHub repository containing this codebase.
- Create a new **Web Service**:
  - **Environment/Runtime**: Python
  - **Build Command**: `pip install -r requirements.txt`
  - **Start Command**: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
  - **Plan**: Free
  - **Environment Variables**: Add `HF_REPO_ID` and `HF_TOKEN` (under Environment tab).
- Note: Render free tier services automatically spin down after 15 minutes of inactivity. The Streamlit app includes built-in wake-up spinner logic to ping and wait for the API to boot on initial load.

### 3. Streamlit Community Cloud (Frontend App)
- Go to [share.streamlit.io](https://share.streamlit.io) and register.
- Create a **New App**, connecting your GitHub repo.
- **Main file path**: `frontend/app.py`
- Open **Advanced settings** and define `API_URL` under Secrets:
  ```toml
  API_URL = "https://your-api-subdomain.onrender.com"
  ```
- Deploy! Your app will be live at `https://<your-subdomain>.streamlit.app`.
