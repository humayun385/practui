import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="EcoVulnerability AI", page_icon="🌍", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1450px;}
[data-testid="stMetric"] {background: rgba(100,120,150,.08); padding: 14px; border-radius: 10px;}
.small-note {font-size: .86rem; color: #8993a4;}
</style>
""", unsafe_allow_html=True)

st.title("🌍 EcoVulnerability AI")
st.caption("A research prototype for household socioeconomic analysis, latent-factor exploration, segmentation and food-insecurity modelling.")
st.warning("Research prototype only. Predictions and scores are not official poverty classifications, policy decisions or causal conclusions.")

@st.cache_data
def load_demo():
    rng = np.random.default_rng(42)
    n = 1200
    financial = rng.normal(0, 1, n)
    employment = 0.35 * financial + rng.normal(0, 1, n)
    human = rng.normal(0, 1, n)
    living = 0.25 * financial + rng.normal(0, 1, n)
    size = rng.integers(1, 11, n)
    rural = rng.integers(0, 2, n)
    province = rng.choice(["Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan"], n, p=[.52,.24,.17,.07])

    income = np.clip(65000 + financial*22000 + employment*9000 + rng.normal(0,10000,n), 5000, None)
    savings = np.clip(15000 + financial*9000 + rng.normal(0,6000,n), 0, None)
    debt = np.clip(30000 - financial*11000 + rng.normal(0,9000,n), 0, None)
    job_stability = np.clip(3.2 + employment*1.1 + rng.normal(0,.7,n), 1, 5)
    employment_status = np.where(employment > -0.8, "Employed", rng.choice(["Unemployed","Not in labour force"], n))
    education_years = np.clip(9 + human*3 + rng.normal(0,2,n), 0, 18)
    literacy = (education_years >= 5).astype(int)
    school_attendance = np.clip(0.75 + human*.12 + rng.normal(0,.08,n), 0, 1)
    housing_quality = np.clip(3.1 + living*.8 + rng.normal(0,.6,n), 1, 5)
    sanitation = np.clip(3.2 + living*.9 + rng.normal(0,.6,n), 1, 5)
    electricity = np.clip(4.1 + living*.3 + rng.normal(0,.4,n), 1, 5)
    assets = np.clip(5 + financial*1.8 + living*1.2 + rng.normal(0,1.5,n), 0, 15)

    logit = -1.15 - .000018*income + .000014*debt + .17*size - .23*education_years - .25*housing_quality + .45*rural
    prob = 1/(1+np.exp(-logit))
    insecure = rng.binomial(1, prob)
    df = pd.DataFrame({
        "household_id":[f"DEMO{i:04d}" for i in range(n)],
        "province":province, "rural_urban":np.where(rural==1,"Rural","Urban"),
        "household_size":size, "monthly_income":income.round(0),
        "savings":savings.round(0), "debt":debt.round(0),
        "job_stability":job_stability.round(2), "employment_status":employment_status,
        "education_years":education_years.round(1), "literacy":literacy,
        "school_attendance_rate":school_attendance.round(2),
        "housing_quality":housing_quality.round(2), "sanitation_score":sanitation.round(2),
        "electricity_access_score":electricity.round(2), "asset_count":assets.round(0),
        "food_insecure":insecure
    })
    # Add a small amount of missingness to make the demo realistic
    for col in ["monthly_income", "education_years", "job_stability"]:
        idx = rng.choice(n, 18, replace=False)
        df.loc[idx, col] = np.nan
    return df

def read_uploaded(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    if name.endswith(".sav") or name.endswith(".zsav"):
        try:
            import pyreadstat
            return pyreadstat.read_sav(io.BytesIO(raw))[0]
        except ImportError:
            raise ValueError("Install pyreadstat to read SPSS files: pip install pyreadstat")
    if name.endswith(".dta"):
        try:
            import pyreadstat
            return pyreadstat.read_dta(io.BytesIO(raw))[0]
        except ImportError:
            raise ValueError("Install pyreadstat to read STATA files: pip install pyreadstat")
    raise ValueError("Supported formats: CSV, XLSX, SAV, DTA")

def numeric_frame(frame, columns):
    out = frame[columns].copy()
    for c in columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def make_preprocessor(frame):
    numeric = frame.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)])

with st.sidebar:
    st.header("Data source")
    source = st.radio("Choose data", ["Use built-in demo data", "Upload my dataset"])
    uploaded = None
    if source == "Upload my dataset":
        uploaded = st.file_uploader("Upload CSV, Excel, SPSS or STATA", type=["csv","xlsx","xls","sav","zsav","dta"])
    st.divider()
    st.caption("The built-in data is synthetic and is only for testing the application's workflow.")

try:
    if source == "Use built-in demo data":
        df = load_demo()
        data_label = "Synthetic demonstration dataset"
    elif uploaded is not None:
        df = read_uploaded(uploaded)
        data_label = uploaded.name
    else:
        st.info("Upload a dataset in the sidebar, or select the built-in demo data.")
        st.stop()
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

st.session_state["working_df"] = df.copy()
st.caption(f"Loaded: **{data_label}** · {len(df):,} rows · {len(df.columns):,} columns")

tabs = st.tabs(["Overview & ETL", "EDA", "Factor analysis", "Vulnerability index", "Clustering", "Prediction", "Export"])

with tabs[0]:
    st.subheader("1. Dataset overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Households / rows", f"{len(df):,}")
    c2.metric("Variables", f"{len(df.columns):,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    st.write("Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.write("Column types and missingness")
    profile = pd.DataFrame({
        "variable": df.columns,
        "data_type": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(df[c].isna().mean()*100,2) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)
    st.download_button("Download current dataset as CSV", df.to_csv(index=False).encode("utf-8"),
                       "household_data_export.csv", "text/csv")
    st.info("This prototype profiles and exports data. It does not silently alter the original uploaded dataset. Cleaning choices should be documented in your research.")

with tabs[1]:
    st.subheader("2. Exploratory data analysis")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    all_cols = df.columns.tolist()
    if not numeric_cols:
        st.warning("No numeric columns found. Convert appropriate variables to numeric values before numerical EDA.")
    else:
        chosen = st.selectbox("Select a numeric variable", numeric_cols, key="eda_num")
        col1,col2 = st.columns(2)
        with col1:
            fig = px.histogram(df, x=chosen, marginal="box", title=f"Distribution of {chosen}")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            group_candidates = [c for c in all_cols if c != chosen and df[c].nunique(dropna=True) <= 15]
            if group_candidates:
                group = st.selectbox("Compare by category", group_candidates, key="eda_group")
                temp = df[[chosen,group]].dropna()
                fig2 = px.box(temp, x=group, y=chosen, title=f"{chosen} by {group}")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.caption("No low-cardinality grouping variable found.")
        st.write("Numeric correlation matrix")
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True)
            fig3 = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, title="Pearson correlation matrix")
            st.plotly_chart(fig3, use_container_width=True)
        st.write("Descriptive statistics")
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

with tabs[2]:
    st.subheader("3. Exploratory Factor Analysis (EFA)")
    st.markdown("Select a theoretically coherent set of continuous or ordinal indicators. Do not include IDs, target variables, nominal category codes, or variables that directly reveal the prediction outcome.")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    default_fa = [c for c in numeric_cols if c not in ["food_insecure"] and df[c].nunique(dropna=True)>5]
    fa_cols = st.multiselect("Variables for factor analysis", numeric_cols, default=default_fa[:8])
    n_factors = st.slider("Number of factors to extract", 1, max(1, min(8, len(fa_cols))), min(3, max(1, len(fa_cols))))
    rotation = st.selectbox("Rotation", ["varimax", "promax", "oblimin", "none"])
    if st.button("Run factor analysis", type="primary", disabled=len(fa_cols)<3):
        try:
            from factor_analyzer import FactorAnalyzer
            from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
            x = numeric_frame(df, fa_cols)
            # Median imputation for this exploratory prototype; document this choice.
            x = x.fillna(x.median(numeric_only=True))
            # Remove constant columns
            x = x.loc[:, x.nunique(dropna=True)>1]
            if x.shape[1] < 3:
                st.error("At least three non-constant variables are required.")
            else:
                kmo_all, kmo_model = calculate_kmo(x)
                bartlett_chi, bartlett_p = calculate_bartlett_sphericity(x)
                rot = None if rotation == "none" else rotation
                fa = FactorAnalyzer(n_factors=min(n_factors, x.shape[1]), rotation=rot, method="minres")
                fa.fit(x)
                loadings = pd.DataFrame(fa.loadings_, index=x.columns,
                                        columns=[f"Factor {i+1}" for i in range(fa.loadings_.shape[1])])
                scores = pd.DataFrame(fa.transform(x), columns=loadings.columns, index=df.index)
                st.session_state["fa_scores"] = scores
                st.session_state["fa_loadings"] = loadings
                st.session_state["fa_columns"] = list(x.columns)
                st.session_state["fa_model"] = fa
                a,b,c = st.columns(3)
                a.metric("Overall KMO", f"{kmo_model:.3f}")
                b.metric("Bartlett p-value", f"{bartlett_p:.3g}")
                c.metric("Factors extracted", fa.loadings_.shape[1])
                st.write("Factor loadings")
                st.dataframe(loadings.style.format("{:.3f}"), use_container_width=True)
                fig = px.imshow(loadings, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                                zmin=-1, zmax=1, title="Rotated factor loading matrix")
                st.plotly_chart(fig, use_container_width=True)
                st.write("Variance information")
                ev, _ = fa.get_eigenvalues()
                st.dataframe(pd.DataFrame({"component":range(1,len(ev)+1),"eigenvalue":ev}), use_container_width=True)
                st.write("Household factor scores")
                st.dataframe(scores.head(20), use_container_width=True)
                st.download_button("Download factor scores", scores.to_csv(index=False).encode(),
                                   "factor_scores.csv", "text/csv")
                st.caption("Exploratory output only. Factor count, correlation type, rotation, missing-data strategy and validity need research justification. For ordinal/binary indicators, consider polychoric/tetrachoric or categorical latent-variable methods.")
        except ImportError:
            st.error("Factor-analysis package is missing. Install requirements.txt (factor-analyzer).")
        except Exception as exc:
            st.error(f"Factor Analysis could not run: {exc}")
    elif len(fa_cols)<3:
        st.info("Select at least three suitable numeric variables.")

with tabs[3]:
    st.subheader("4. Multidimensional vulnerability index")
    st.markdown("This module creates an illustrative composite index from factor scores. It is not an official poverty measure.")
    if "fa_scores" not in st.session_state:
        st.info("Run Factor Analysis first. Its factor scores will appear here.")
    else:
        scores = st.session_state["fa_scores"].copy()
        # Orient dimensions by sign chosen by user; FA signs are mathematically arbitrary.
        st.write("Choose the direction so higher values consistently mean greater vulnerability.")
        directions = {}
        cols = st.columns(min(3, len(scores.columns)))
        for i,c in enumerate(scores.columns):
            with cols[i % len(cols)]:
                directions[c] = st.selectbox(f"{c} direction", ["Higher = more vulnerable","Higher = less vulnerable"],
                                             key=f"dir_{c}")
        weights = {}
        st.write("Set dimension weights (they will be normalized to sum to 1).")
        for c in scores.columns:
            weights[c] = st.number_input(f"Weight: {c}", min_value=0.0, max_value=1.0,
                                          value=round(1/len(scores.columns),3), step=0.05, key=f"w_{c}")
        if st.button("Calculate vulnerability index"):
            total = sum(weights.values())
            if total <= 0:
                st.error("At least one weight must be greater than zero.")
            else:
                oriented = scores.copy()
                for c in scores.columns:
                    if directions[c] == "Higher = less vulnerable":
                        oriented[c] = -oriented[c]
                norm_weights = {c:weights[c]/total for c in scores.columns}
                raw_index = sum(oriented[c]*norm_weights[c] for c in scores.columns)
                # Min-max display scaling; underlying raw scores are also downloadable.
                scaled = (raw_index - raw_index.min()) / (raw_index.max()-raw_index.min()+1e-12) * 100
                result = pd.DataFrame({"vulnerability_index_0_100":scaled,
                                       "vulnerability_index_raw":raw_index})
                st.session_state["vulnerability_index"] = result
                st.metric("Average index (0–100)", f"{scaled.mean():.1f}")
                st.plotly_chart(px.histogram(result, x="vulnerability_index_0_100",
                                             title="Distribution of illustrative vulnerability index"), use_container_width=True)
                st.dataframe(result.head(20), use_container_width=True)
                st.download_button("Download index", result.to_csv(index=False).encode(),
                                   "vulnerability_index.csv", "text/csv")
                st.caption("Weights are user-selected, not estimated from an official standard. Report the orientation and weighting method. Min-max values depend on the analysed sample.")

with tabs[4]:
    st.subheader("5. Household segmentation")
    st.markdown("K-Means clustering on factor scores, if available; otherwise select numeric variables.")
    if "fa_scores" in st.session_state:
        cluster_data = st.session_state["fa_scores"].copy()
        label = "Factor scores"
    else:
        choices = df.select_dtypes(include=np.number).columns.tolist()
        cluster_cols = st.multiselect("Select numeric clustering variables", choices, default=choices[:4], key="cluster_cols")
        cluster_data = numeric_frame(df, cluster_cols) if cluster_cols else pd.DataFrame()
        label = "Selected numeric variables"
    k = st.slider("Number of clusters (k)", 2, 8, 3)
    if st.button("Run K-Means", disabled=cluster_data.shape[1]<2):
        from sklearn.metrics import silhouette_score, davies_bouldin_score
        x = cluster_data.replace([np.inf,-np.inf],np.nan)
        x = x.fillna(x.median()).fillna(0)
        x_scaled = StandardScaler().fit_transform(x)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        silhouette = silhouette_score(x_scaled, labels) if len(np.unique(labels))>1 else np.nan
        db = davies_bouldin_score(x_scaled, labels)
        st.session_state["cluster_labels"] = pd.Series(labels, index=df.index, name="cluster")
        a,b = st.columns(2)
        a.metric("Silhouette score", f"{silhouette:.3f}")
        b.metric("Davies–Bouldin index", f"{db:.3f}")
        pca = PCA(n_components=2)
        coords = pca.fit_transform(x_scaled)
        plot_df = pd.DataFrame({"PC1":coords[:,0],"PC2":coords[:,1],"Cluster":labels.astype(str)})
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="Cluster",
                                   title=f"K-Means clusters using {label}"), use_container_width=True)
        st.write("Cluster sizes")
        st.dataframe(pd.Series(labels).value_counts().sort_index().rename("households"), use_container_width=True)
        st.caption("Clusters are statistical groupings, not official household categories. Test stability and interpret profiles before assigning names.")
    if cluster_data.shape[1]<2:
        st.info("Select at least two variables or run Factor Analysis first.")

with tabs[5]:
    st.subheader("6. Food insecurity prediction")
    st.markdown("Choose a target variable and predictor columns. The app automatically preprocesses numeric and categorical predictors.")
    target = st.selectbox("Target variable", df.columns, index=(df.columns.get_loc("food_insecure") if "food_insecure" in df.columns else 0))
    possible_features = [c for c in df.columns if c != target and c.lower() not in ["household_id","id","serial_no"]]
    default_features = [c for c in possible_features if c in [
        "monthly_income","savings","debt","job_stability","employment_status",
        "education_years","literacy","housing_quality","sanitation_score",
        "electricity_access_score","household_size","rural_urban","province","asset_count"
    ]]
    features = st.multiselect("Predictor variables", possible_features, default=default_features)
    task = st.radio("Prediction task", ["Classification", "Regression"], horizontal=True)
    model_name = st.selectbox("Model", ["Logistic Regression","Random Forest"])
    test_size = st.slider("Test set proportion", 0.15, 0.40, 0.25, 0.05)
    if st.button("Train and evaluate model", type="primary", disabled=(len(features)==0 or target in features)):
        work = df[features + [target]].dropna(subset=[target]).copy()
        X = work[features]
        y = work[target]
        if task == "Classification":
            if y.nunique() < 2:
                st.error("Classification requires at least two target classes.")
            elif y.nunique() > 20:
                st.error("Target has more than 20 unique values. Check whether it is categorical or choose regression.")
            else:
                stratify = y if y.value_counts().min() >= 2 else None
                try:
                    X_train,X_test,y_train,y_test = train_test_split(
                        X,y,test_size=test_size,random_state=42,stratify=stratify)
                    numeric = X.select_dtypes(include=np.number).columns.tolist()
                    categorical = [c for c in features if c not in numeric]
                    pre = ColumnTransformer([
                        ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
                        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                         ("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)
                    ])
                    estimator = LogisticRegression(max_iter=1500,class_weight="balanced") if model_name=="Logistic Regression" else RandomForestClassifier(n_estimators=300,random_state=42,class_weight="balanced")
                    pipe = Pipeline([("preprocess",pre),("model",estimator)])
                    pipe.fit(X_train,y_train)
                    pred = pipe.predict(X_test)
                    a,b,c,d = st.columns(4)
                    a.metric("Accuracy",f"{accuracy_score(y_test,pred):.3f}")
                    b.metric("Precision",f"{precision_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                    c.metric("Recall",f"{recall_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                    d.metric("F1-score",f"{f1_score(y_test,pred,average='weighted',zero_division=0):.3f}")
                    if y.nunique()==2 and hasattr(pipe,"predict_proba"):
                        try:
                            probs = pipe.predict_proba(X_test)[:,1]
                            st.metric("ROC-AUC",f"{roc_auc_score(y_test,probs):.3f}")
                        except Exception:
                            pass
                    labels = list(pipe.named_steps["model"].classes_)
                    cm = confusion_matrix(y_test,pred,labels=labels)
                    st.plotly_chart(px.imshow(cm,text_auto=True,x=[str(x) for x in labels],
                                              y=[str(x) for x in labels],labels={"x":"Predicted","y":"Actual"},
                                              title="Confusion matrix"),use_container_width=True)
                    st.text("Classification report\n"+classification_report(y_test,pred,zero_division=0))
                    st.session_state["trained_pipeline"] = pipe
                    st.session_state["trained_features"] = features
                    st.session_state["trained_target"] = target
                    st.session_state["task"] = task
                    st.success("Model trained. This is a baseline random split; use survey-aware validation before reporting research results.")
                except Exception as exc:
                    st.error(f"Model training failed: {exc}")
        else:
            y_num = pd.to_numeric(y,errors="coerce")
            valid = y_num.notna()
            X,y_num = X.loc[valid],y_num.loc[valid]
            if len(y_num)<20:
                st.error("Not enough valid numeric target observations for regression.")
            else:
                X_train,X_test,y_train,y_test = train_test_split(X,y_num,test_size=test_size,random_state=42)
                numeric = X.select_dtypes(include=np.number).columns.tolist()
                categorical = [c for c in features if c not in numeric]
                pre = ColumnTransformer([
                    ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
                    ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)
                ])
                estimator = RandomForestRegressor(n_estimators=300,random_state=42) 
                pipe = Pipeline([("preprocess",pre),("model",estimator)])
                pipe.fit(X_train,y_train)
                pred = pipe.predict(X_test)
                a,b,c = st.columns(3)
                a.metric("MAE",f"{mean_absolute_error(y_test,pred):.3f}")
                b.metric("RMSE",f"{mean_squared_error(y_test,pred)**.5:.3f}")
                c.metric("R²",f"{r2_score(y_test,pred):.3f}")
                st.session_state["trained_pipeline"] = pipe
                st.session_state["trained_features"] = features
                st.session_state["trained_target"] = target
                st.session_state["task"] = task
                st.success("Regression model trained.")
    if "trained_pipeline" in st.session_state:
        st.divider()
        st.write("Try a single-record prediction")
        pipe = st.session_state["trained_pipeline"]
        feat = st.session_state["trained_features"]
        with st.form("single_prediction"):
            values = {}
            cols = st.columns(2)
            for i,c in enumerate(feat):
                series = df[c]
                with cols[i%2]:
                    if pd.api.types.is_numeric_dtype(series):
                        values[c] = st.number_input(c, value=float(pd.to_numeric(series,errors="coerce").median()) if pd.to_numeric(series,errors="coerce").notna().any() else 0.0)
                    else:
                        opts = series.dropna().astype(str).unique().tolist()
                        values[c] = st.selectbox(c,opts if opts else ["Unknown"])
            submitted = st.form_submit_button("Predict")
        if submitted:
            one = pd.DataFrame([values])
            result = pipe.predict(one)[0]
            if st.session_state["task"]=="Classification" and hasattr(pipe,"predict_proba"):
                st.success(f"Predicted class: {result} · Estimated class probabilities: {np.round(pipe.predict_proba(one)[0],3)}")
            else:
                st.success(f"Predicted value: {result:.3f}")

with tabs[6]:
    st.subheader("7. Export research outputs")
    st.write("Download the loaded dataset, factor scores, vulnerability index and cluster labels where generated.")
    if "fa_scores" in st.session_state:
        st.download_button("Download factor scores CSV",st.session_state["fa_scores"].to_csv(index=False).encode(),
                           "factor_scores.csv","text/csv")
    if "vulnerability_index" in st.session_state:
        st.download_button("Download vulnerability index CSV",st.session_state["vulnerability_index"].to_csv(index=False).encode(),
                           "vulnerability_index.csv","text/csv")
    if "cluster_labels" in st.session_state:
        st.download_button("Download cluster assignments CSV",st.session_state["cluster_labels"].to_csv(index=False).encode(),
                           "cluster_assignments.csv","text/csv")
    st.download_button("Download current data CSV",df.to_csv(index=False).encode(),
                       "current_household_data.csv","text/csv")

st.divider()
st.caption("EcoVulnerability AI · Academic prototype · Use real survey documentation, sampling weights, appropriate measurement methods and leakage-safe validation before drawing research conclusions.")
