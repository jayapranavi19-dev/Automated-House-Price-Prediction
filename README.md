# Automated-House-Price-Prediction
Developed by Lakkoju Pranavi

A highly efficient and well-structured machine learning application designed to accurately estimate real estate valuations. By analyzing essential structural and environmental attributes-such as median income, home age, and room counts the system replaces traditional, manual appraisals with an advanced, data-driven forecasting engine.
# Project Structure & Workflow
The project follows a modular, sequential data science pipeline:
Data Ingestion: Loads the California Housing dataset containing socioeconomic and structural neighborhood metrics.
Feature Engineering: Scales the input data to ensure balanced model training.
Validation Setup: Segregates data into distinct subsets to prevent overfitting.
Core Engine: Computes predictions using a linear regression baseline.
Reporting: Outputs numerical accuracy scores and visual diagnostic plots.
# Implementation Tools
The entire system is implemented using a well-structured and standard Python ecosystem:
Python: The foundational language used to script the automation.
Pandas & NumPy: Used for efficient tabular data manipulation, matrix operations, and handling data frames.
Scikit-Learn: The core machine learning toolkit used for data splitting (train_test_split), normalization (StandardScaler), model fitting (LinearRegression), and error tracking.
Matplotlib & Seaborn: Used to generate clear, intuitive actual-versus-predicted price scatter plots.
# Core Working Mechanism
The system transforms raw data into a price estimate in four sequential steps:
Normalization: It applies a StandardScaler to the features. This ensures that large numerical values (like a population of 5,000) do not mathematically overpower small, essential values (like a 3-bedroom count).
The 80/20 Split: It divides the data into an 80% Training set (to let the algorithm learn patterns) and a 20% Testing set (kept hidden to test real-world accuracy).
Linear Regression: The model fits a "line of best fit" by assigning specific mathematical weights to each feature based on how much it influences the house price.
Evaluation: It evaluates the predictions against the hidden test data using Mean Squared Error (MSE) and R-squared (R^2) metrics to calculate exactly how accurate the model is.
