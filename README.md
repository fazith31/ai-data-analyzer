# AI Data Analyzer

An AI-powered Django web application and Progressive Web App (PWA) for uploading datasets, generating automated visual charts, and querying data using natural language.

## Features
- **Dataset Upload & Management:** Upload Excel/CSV datasets and inspect column summaries.
- **Automated Visualizations:** Generates multi-chart visual analytics dashboards automatically.
- **AI Insights & Q&A:** Ask natural-language questions about uploaded data and generate structured AI reports.
- **Desktop & Mobile PWA Support:** Installable as a Progressive Web App with Render cloud deployment support.

## Tech Stack
- **Backend:** Python, Django
- **Data & AI:** Pandas, Matplotlib/Seaborn, LLM API integration
- **Frontend:** HTML5, CSS3, JavaScript (PWA Service Worker & Manifest)
- **Deployment:** Render (render.yaml, Procfile, build.sh)

## Local Setup
1. Clone the repository: `git clone https://github.com/fazith31/ai-data-analyzer.git`
2. Navigate into the project folder: `cd ai-data-analyzer/dataanalyzer`
3. Create and activate a virtual environment: `python -m venv venv` then `venv\Scripts\activate`
4. Install dependencies and copy env template: `pip install -r requirements.txt` then `copy .env.example .env`
5. Run migrations and start the server: `python manage.py migrate` then `python manage.py runserver`
