# HashTag Intelligence & Trend Analysis

An AI-powered social media analytics platform designed to analyze
hashtag trends, identify crisis-related content, and forecast
hashtag popularity using Natural Language Processing and
Machine Learning.

## Key Features

- Social media data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Hashtag extraction and frequency analysis
- Trending topic identification
- Crisis and emergency detection
- TF-IDF based text vectorization
- Hashtag popularity forecasting
- Interactive analytics dashboard

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Text Preprocessing |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Architecture

```mermaid
flowchart TD
    A[Social Media Datasets] --> B[Data Preprocessing]
    B --> C[Exploratory Data Analysis]
    B --> D[NLP and Feature Extraction]
    D --> E[TF-IDF Vectorization]
    E --> F[Machine Learning Model]
    C --> G[Hashtag Trend Analysis]
    F --> H[Crisis Detection]
    G --> I[Streamlit Dashboard]
    H --> I
```

## Project Structure

```text
HashTag-Intelligence/
├── hashtag_intel_ui/
│   ├── app.py
│   ├── emergency_model.pkl
│   └── tfidf_vectorizer.pkl
├── Hashtag_Intelligence_Project.ipynb
├── hashtag_intelligence_project.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Datasets

The project uses historical Twitter data and disaster-related
text datasets.

- COVID-19 Twitter Dataset (April–June 2020)
- Disaster-related text dataset

Datasets are excluded from the repository due to their size.
Obtain them from their original authorized sources and restore
the expected dataset paths before running the application.

## Installation

Clone the repository:

```bash
git clone https://github.com/vedikagupta08/HashTag-Intelligence.git
cd HashTag-Intelligence
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
cd hashtag_intel_ui
streamlit run app.py
```

## Applications

- Social media monitoring
- Public opinion and trend analysis
- Crisis awareness
- Marketing intelligence
- Emerging topic identification
- Data-driven decision-making

## Future Enhancements

- Live social media API integration
- Multilingual sentiment analysis
- Automated ETL pipelines
- Database integration
- Real-time trend monitoring

## Author

**Vedika Gupta**

B.Tech Computer Science and Engineering

GitHub: https://github.com/vedikagupta08