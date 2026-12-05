# EcoVulnerability AI — FYP Prototype

## What this prototype does
- Loads built-in synthetic household data or user-uploaded CSV / Excel / SPSS / STATA data.
- Profiles data quality and provides basic EDA.
- Runs exploratory Factor Analysis (KMO, Bartlett, loadings, scores).
- Builds an illustrative weighted vulnerability index from factor scores.
- Runs K-Means household segmentation.
- Trains baseline classification or regression models.
- Produces basic model evaluation and single-record predictions.
- Exports data and analytical outputs.

## Important
The built-in dataset is entirely synthetic. It is only for testing the app interface and workflow. It is NOT PBS data and must never be used as evidence about Pakistani households.

This is an educational prototype, not a validated policy tool. The current EFA implementation uses numeric variables and median imputation as a simple demonstration. Real HIES analysis requires careful variable selection, survey documentation, appropriate treatment of ordinal/categorical variables, survey weights/design, leakage prevention, validation and methodological justification.

The vulnerability index uses user-entered weights and sample min-max scaling. It is not an official poverty or deprivation index.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP.
3. Open Command Prompt or PowerShell in the extracted folder.
4. Create an environment:
   `py -m venv .venv`
5. Activate it:
   PowerShell: `.venv\Scripts\Activate.ps1`
   Command Prompt: `.venv\Scripts\activate.bat`
6. Install packages:
   `python -m pip install --upgrade pip`
   `pip install -r requirements.txt`
7. Run:
   `streamlit run app.py`
8. Open the local URL shown in the terminal, usually http://localhost:8501.

## First test
Choose "Use built-in demo data". Test the Overview, EDA, Factor Analysis, Vulnerability Index, Clustering and Prediction tabs. For Factor Analysis, select at least three suitable numeric variables. Do not include household_id or the food_insecure target in the factor analysis.

## Test with your own data
Use the sidebar to upload CSV, XLSX, SAV or DTA. The application expects one row per household for the simple workflow. Review the data dictionary and confirm the meaning/coding of every variable before analysis.

## Suggested next development steps
1. Map the actual HIES files and household identifiers.
2. Implement survey-weight-aware descriptive estimates and validation.
3. Select suitable categorical/ordinal factor-analysis methods where needed.
4. Define the FIES target using official scoring rules.
5. Add grouped/cluster-aware validation and calibrated risk estimates.
6. Add SHAP after the modelling design is finalized.
