📡 Telecom Customer Churn Prediction
A machine learning web application that predicts whether a telecom customer is likely to churn (stop using the service), built with Python, Scikit-learn, and Streamlit.

🚀 Live Demo
👉 Click here to view the app (replace with your Streamlit URL after deploying)

📌 Problem Statement
Customer churn is a major challenge in the telecom industry. This app helps businesses identify at-risk customers early so they can take proactive retention actions.

🧠 Model

Algorithm: Logistic Regression
Library: Scikit-learn
Input Features: 19 customer attributes including demographics, services, and billing info
Output: Churn (1) or No Churn (0) with probability score


📂 Project Structure
TELE_CUSTOMER_CHURN/
│
├── app.py                  # Streamlit web application
├── EDA_Analysis.ipynb      # Exploratory Data Analysis & model training
├── Churn_Data.csv          # Dataset
├── model.pkl               # Trained Logistic Regression model
├── labelencoder.pkl        # Label encoder used during preprocessing
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

⚙️ Features

Predict churn probability for any customer in real time
Interactive dark-themed UI with 3-column layout
Visual donut chart showing churn vs retention probability
Covers all 19 features: demographics, services, and billing


🛠️ How to Run Locally

Clone the repository

bashgit clone https://github.com/YOUR_USERNAME/tele-customer-churn.git
cd tele-customer-churn

Install dependencies

bashpip install -r requirements.txt

Run the app

bashpython -m streamlit run app.py

📊 Dataset
The dataset used is the Telco Customer Churn dataset containing 7,043 customer records with 20 features including demographics, account information, and subscribed services.

🧰 Tech Stack
ToolPurposePythonCore languagePandas & NumPyData processingScikit-learnMachine learningMatplotlib & SeabornEDA visualizationsStreamlitWeb app frameworkPlotlyInteractive charts