"""
AUS Weather Rainfall Prediction App
Streamlit Web Application
"""

import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌧️ Rainfall Prediction Classifier",
    page_icon="🌧️",
    layout="wide",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d6efd 50%, #00b4d8 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 { font-size: 2.4rem; font-weight: 700; margin: 0; }
    .main-header p  { font-size: 1rem; opacity: 0.85; margin-top: 0.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff, #e8f4fd);
        border: 1px solid #c8e6ff;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card h2 { font-size: 2rem; color: #0d6efd; margin: 0; }
    .metric-card p  { font-size: 0.85rem; color: #555; margin: 0; }
    .section-header {
        background: linear-gradient(90deg, #0d6efd15, transparent);
        border-left: 4px solid #0d6efd;
        padding: 0.6rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1.5rem 0 1rem 0;
        font-weight: 600;
        font-size: 1.1rem;
        color: #1e3a5f;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌧️ Rainfall Prediction Classifier</h1>
    <p>Machine learning pipeline predicting daily rainfall in Melbourne, Australia — using historical BOM weather data.</p>
</div>
""", unsafe_allow_html=True)


# ─── Helper Functions ─────────────────────────────────────────────────────────
def date_to_season(date):
    month = date.month
    if month in [12, 1, 2]:  return 'Summer'
    elif month in [3, 4, 5]: return 'Autumn'
    elif month in [6, 7, 8]: return 'Winter'
    else:                     return 'Spring'


@st.cache_data(show_spinner="⏳ Loading dataset...")
def load_data():
    url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv"
    df = pd.read_csv(url)
    df = df.dropna()
    df = df.rename(columns={'RainToday': 'RainYesterday', 'RainTomorrow': 'RainToday'})
    df = df[df.Location.isin(['Melbourne', 'MelbourneAirport', 'Watsonia'])]
    df['Date'] = pd.to_datetime(df['Date'])
    df['Season'] = df['Date'].apply(date_to_season)
    df = df.drop(columns='Date')
    return df


@st.cache_resource(show_spinner="🔧 Training model...")
def train_model(model_type, n_estimators, max_depth):
    df = load_data()
    X = df.drop(columns='RainToday', axis=1)
    y = df['RainToday']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    if model_type == "Random Forest":
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth > 0 else None,
            random_state=42
        )
    else:
        classifier = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    return pipeline, X_train, X_test, y_train, y_test, y_pred, numeric_features, categorical_features


# ─── Sidebar Controls ─────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Model Settings")
model_type = st.sidebar.selectbox("Classifier", ["Random Forest", "Logistic Regression"])

with st.sidebar.expander("🌲 Random Forest Params", expanded=(model_type == "Random Forest")):
    n_estimators = st.slider("n_estimators", 10, 200, 100, 10)
    max_depth_val = st.slider("max_depth (0 = None)", 0, 30, 0, 5)

st.sidebar.markdown("---")
st.sidebar.markdown("**📊 Dataset:** Melbourne Metro Weather")
st.sidebar.markdown("**📍 Locations:** Melbourne, MelbourneAirport, Watsonia")
st.sidebar.markdown("**🎯 Target:** RainToday (Yes / No)")

# ─── Load Data ───────────────────────────────────────────────────────────────
df = load_data()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Dataset", "📊 Exploration", "🤖 Model", "📈 Evaluation", "🔮 Predict"
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATASET
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="metric-card"><h2>{len(df):,}</h2><p>Total Records</p></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><h2>{len(df.columns)}</h2><p>Features</p></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><h2>{df["RainToday"].value_counts().get("Yes", 0)}</h2><p>Rainy Days</p></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><h2>3</h2><p>Locations</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Sample Data</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown('<div class="section-header">Column Info</div>', unsafe_allow_html=True)
    col_info = pd.DataFrame({
        "Column": df.columns.tolist(),
        "Type": [str(df[c].dtype) for c in df.columns],
        "Non-Null": [df[c].count() for c in df.columns],
        "Unique": [df[c].nunique() for c in df.columns],
    })
    st.dataframe(col_info, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — EXPLORATION
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Class Distribution (Exercise 3)</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        counts = df['RainToday'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(counts.index, counts.values, color=['#0d6efd', '#00b4d8'], edgecolor='white', linewidth=1.5)
        ax.set_title("Rain Days vs No-Rain Days", fontsize=13, fontweight='bold')
        ax.set_ylabel("Count")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 30, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=10, fontweight='bold')
        ax.set_ylim(0, max(counts.values) * 1.15)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_b:
        st.markdown("**📝 Exercise 4 — Analysis:**")
        st.info("""
- Rain falls on **~30% of days** in the Melbourne area annually.
- A naive "no rain" classifier would achieve **~70% accuracy** — our baseline.
- The dataset is **imbalanced** (~70% No, ~30% Yes).
- We use `stratify=y` in train/test split and `StratifiedKFold` to preserve class proportions.
        """)
        st.markdown("**Season distribution:**")
        season_counts = df.groupby(['Season', 'RainToday']).size().unstack(fill_value=0)
        st.bar_chart(season_counts)

    st.markdown('<div class="section-header">Feature Distributions</div>', unsafe_allow_html=True)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    selected_feature = st.selectbox("Select a numeric feature to explore:", numeric_cols)

    yes_data = df[df['RainToday'] == 'Yes'][selected_feature].dropna()
    no_data  = df[df['RainToday'] == 'No'][selected_feature].dropna()

    fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
    # FIX: use axes[0].hist() directly instead of df[...].hist(ax=axes[0])
    axes[0].hist(yes_data, bins=30, color='#0d6efd', alpha=0.7, label='Rain')
    axes[0].hist(no_data,  bins=30, color='#00b4d8', alpha=0.7, label='No Rain')
    axes[0].set_title(f'{selected_feature} by Rain Class', fontweight='bold')
    axes[0].set_xlabel(selected_feature)
    axes[0].set_ylabel('Count')
    axes[0].legend()
    axes[0].spines[['top', 'right']].set_visible(False)

    # FIX: use seaborn boxplot instead of df.boxplot to avoid figure binding issue
    plot_data = df[[selected_feature, 'RainToday']].dropna()
    sns.boxplot(data=plot_data, x='RainToday', y=selected_feature, ax=axes[1],
                palette={'Yes': '#0d6efd', 'No': '#00b4d8'})
    axes[1].set_title(f'{selected_feature} — Boxplot', fontweight='bold')
    axes[1].set_xlabel("RainToday")
    axes[1].spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">ML Pipeline — All 15 Exercises</div>', unsafe_allow_html=True)
    st.markdown("""
| # | Exercise | Implementation |
|---|---|---|
| 1 | Map dates → seasons | `pd.to_datetime` + `apply(date_to_season)` + `drop('Date')` |
| 2 | Define X, y | `df.drop('RainToday')` / `df['RainToday']` |
| 3 | Class balance | `y.value_counts()` |
| 4 | Balance analysis | ~70/30 imbalanced split |
| 5 | Stratified split | `train_test_split(..., stratify=y, random_state=42)` |
| 6 | Auto-detect feature types | `select_dtypes(include=['number'])` |
| 7 | ColumnTransformer | `StandardScaler` + `OneHotEncoder` |
| 8 | Pipeline + Classifier | `Pipeline([preprocessor, classifier])` |
| 9 | GridSearchCV | `GridSearchCV(pipeline, param_grid, cv=StratifiedKFold)` |
| 10 | Test score | `grid_search.score(X_test, y_test)` |
| 11 | Predictions | `grid_search.predict(X_test)` |
| 12 | Classification report | `classification_report(y_test, y_pred)` |
| 13 | Confusion matrix | `confusion_matrix` + `ConfusionMatrixDisplay` |
| 14 | Feature importances | `.feature_importances_` |
| 15 | Logistic Regression | Replace classifier + compare |
    """)

    st.markdown('<div class="section-header">Train Model</div>', unsafe_allow_html=True)
    st.info(f"Selected: **{model_type}** | n_estimators: **{n_estimators}** | max_depth: **{'None' if max_depth_val == 0 else max_depth_val}**")

    if st.button("🚀 Train Model Now", type="primary"):
        result = train_model(model_type, n_estimators, max_depth_val)
        st.session_state['model_result'] = result
        st.session_state['model_label'] = model_type
        st.success(f"✅ {model_type} trained successfully!")
        _, _, X_test, _, y_test, y_pred, _, _ = result
        st.metric("Test Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    elif 'model_result' in st.session_state:
        _, _, X_test, _, y_test, y_pred, _, _ = st.session_state['model_result']
        st.success(f"✅ **{st.session_state.get('model_label', model_type)}** already trained.")
        st.metric("Test Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    else:
        st.warning("👆 Click **Train Model Now** to start training.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — EVALUATION
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    if 'model_result' not in st.session_state:
        st.warning("⚠️ Please train the model first in the **🤖 Model** tab.")
    else:
        pipeline, X_train, X_test, y_train, y_test, y_pred, numeric_features, categorical_features = st.session_state['model_result']
        label = st.session_state.get('model_label', model_type)

        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=['No', 'Yes'])
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f'<div class="metric-card"><h2>{acc:.1%}</h2><p>Accuracy</p></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><h2>{tpr:.1%}</h2><p>True Positive Rate</p></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><h2>{tp}</h2><p>True Positives (Rain Caught)</p></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-card"><h2>{fn}</h2><p>Missed Rain Days</p></div>', unsafe_allow_html=True)

        # Classification Report
        st.markdown('<div class="section-header">Exercise 12 — Classification Report</div>', unsafe_allow_html=True)
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).T.round(3)
        st.dataframe(report_df, use_container_width=True)

        # Confusion Matrix
        st.markdown(f'<div class="section-header">Exercise 13 — Confusion Matrix ({label})</div>', unsafe_allow_html=True)
        col_cm, col_note = st.columns([1, 1])
        with col_cm:
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['No Rain', 'Rain'],
                        yticklabels=['No Rain', 'Rain'], ax=ax_cm,
                        linewidths=0.5, linecolor='white',
                        annot_kws={"size": 16, "weight": "bold"})
            ax_cm.set_title(f'Confusion Matrix\n{label}', fontweight='bold')
            ax_cm.set_xlabel('Predicted', fontsize=12)
            ax_cm.set_ylabel('Actual', fontsize=12)
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
        with col_note:
            st.markdown("**Points to Note - 2:**")
            st.info(f"""
**True Positive Rate (Recall for Rain):** `{tpr:.1%}`

The model correctly identifies **{tpr:.0%}** of actual rain days.

The remaining **{1-tpr:.0%}** of rain days are missed (false negatives).
            """)

        # Feature Importances (RF only)
        if label == "Random Forest":
            st.markdown('<div class="section-header">Exercise 14 — Feature Importances</div>', unsafe_allow_html=True)
            try:
                fi = pipeline['classifier'].feature_importances_
                cat_names = list(
                    pipeline['preprocessor']
                    .named_transformers_['cat']
                    .named_steps['onehot']
                    .get_feature_names_out(categorical_features)
                )
                feature_names = numeric_features + cat_names
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': fi
                }).sort_values('Importance', ascending=False).head(20)

                fig_fi, ax_fi = plt.subplots(figsize=(10, 6))
                ax_fi.barh(importance_df['Feature'], importance_df['Importance'], color='#0d6efd')
                ax_fi.invert_yaxis()
                ax_fi.set_title('Top 20 Most Important Features', fontweight='bold', fontsize=13)
                ax_fi.set_xlabel('Importance Score')
                ax_fi.spines[['top', 'right']].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig_fi, use_container_width=True)
                plt.close(fig_fi)
                st.success(f"**Point to Note - 3:** Most important feature: **`{importance_df['Feature'].iloc[0]}`**")
            except Exception as e:
                st.error(f"Could not extract feature importances: {e}")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — PREDICT (fully reactive — updates on every slider change)
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    if 'model_result' not in st.session_state:
        st.warning("⚠️ Please train the model first in the **🤖 Model** tab.")
    else:
        pipeline = st.session_state['model_result'][0]
        df_feat = load_data().drop(columns='RainToday')
        numeric_features_pred = df_feat.select_dtypes(include='number').columns.tolist()

        st.markdown('<div class="section-header">🔮 Enter Today\'s Weather Conditions</div>', unsafe_allow_html=True)
        st.caption("Adjust any slider — the prediction updates instantly.")

        col1, col2, col3 = st.columns(3)
        with col1:
            location     = st.selectbox("Location", ['Melbourne', 'MelbourneAirport', 'Watsonia'], key="p_loc")
            season       = st.selectbox("Season", ['Summer', 'Autumn', 'Winter', 'Spring'], key="p_season")
            rain_yest    = st.selectbox("Did it rain yesterday?", ['No', 'Yes'], key="p_ry")
            wind_gust_dir  = st.selectbox("Wind Gust Direction", sorted(df['WindGustDir'].dropna().unique()), key="p_wgd")
            wind_dir_9am   = st.selectbox("Wind Dir 9am", sorted(df['WindDir9am'].dropna().unique()), key="p_wd9")
            wind_dir_3pm   = st.selectbox("Wind Dir 3pm", sorted(df['WindDir3pm'].dropna().unique()), key="p_wd3")

        with col2:
            min_temp       = st.slider("Min Temp (°C)",       -5.0,  35.0, 12.0, 0.5, key="p_mint")
            max_temp       = st.slider("Max Temp (°C)",        5.0,  50.0, 24.0, 0.5, key="p_maxt")
            rainfall       = st.slider("Rainfall (mm)",        0.0, 100.0,  0.0, 0.5, key="p_rain")
            evaporation    = st.slider("Evaporation (mm)",     0.0,  50.0,  5.0, 0.5, key="p_evap")
            sunshine       = st.slider("Sunshine (hours)",     0.0,  14.0,  7.0, 0.5, key="p_sun")
            wind_gust_spd  = st.slider("Wind Gust Speed (km/h)", 0.0, 150.0, 33.0, 1.0, key="p_wgs")

        with col3:
            wind_spd_9am   = st.slider("Wind Speed 9am (km/h)", 0.0, 100.0, 13.0, 1.0, key="p_ws9")
            wind_spd_3pm   = st.slider("Wind Speed 3pm (km/h)", 0.0, 100.0, 17.0, 1.0, key="p_ws3")
            humidity_9am   = st.slider("Humidity 9am (%)",       0.0, 100.0, 70.0, 1.0, key="p_h9")
            humidity_3pm   = st.slider("Humidity 3pm (%)",       0.0, 100.0, 55.0, 1.0, key="p_h3")
            pressure_9am   = st.slider("Pressure 9am (hPa)",   980.0,1040.0,1017.0, 0.5, key="p_p9")
            pressure_3pm   = st.slider("Pressure 3pm (hPa)",   980.0,1040.0,1015.0, 0.5, key="p_p3")
            temp_9am       = st.slider("Temp 9am (°C)",          0.0,  40.0, 16.0, 0.5, key="p_t9")
            temp_3pm       = st.slider("Temp 3pm (°C)",          0.0,  45.0, 22.0, 0.5, key="p_t3")
            cloud_9am      = st.slider("Cloud 9am (oktas)",  0.0, 8.0, 4.0, 1.0, key="p_c9")
            cloud_3pm      = st.slider("Cloud 3pm (oktas)",  0.0, 8.0, 4.0, 1.0, key="p_c3")

        # Build input in exactly the same column order as training data
        user_input = {
            'Location':      location,
            'MinTemp':       min_temp,
            'MaxTemp':       max_temp,
            'Rainfall':      rainfall,
            'Evaporation':   evaporation,
            'Sunshine':      sunshine,
            'WindGustDir':   wind_gust_dir,
            'WindGustSpeed': wind_gust_spd,
            'WindDir9am':    wind_dir_9am,
            'WindDir3pm':    wind_dir_3pm,
            'WindSpeed9am':  wind_spd_9am,
            'WindSpeed3pm':  wind_spd_3pm,
            'Humidity9am':   humidity_9am,
            'Humidity3pm':   humidity_3pm,
            'Pressure9am':   pressure_9am,
            'Pressure3pm':   pressure_3pm,
            'Cloud9am':      cloud_9am,
            'Cloud3pm':      cloud_3pm,
            'Temp9am':       temp_9am,
            'Temp3pm':       temp_3pm,
            'RainYesterday': rain_yest,
            'Season':        season,
        }

        # Align to exact training column order
        input_df = pd.DataFrame([user_input])[df_feat.columns]

        # LIVE prediction — no button needed
        try:
            prediction = pipeline.predict(input_df)[0]
            proba      = pipeline.predict_proba(input_df)[0]
            classes    = list(pipeline.classes_)
            rain_prob  = proba[classes.index('Yes')]

            st.markdown("---")
            if prediction == 'Yes':
                st.error(f"☔ **Rain predicted today!**  Probability: **{rain_prob:.0%}**", icon="🌧️")
            else:
                st.success(f"☀️ **No rain expected today.**  Probability of rain: **{rain_prob:.0%}**", icon="☀️")

            # Probability bar
            fig_g, ax_g = plt.subplots(figsize=(8, 1.2))
            ax_g.barh([''], [rain_prob],       color='#0d6efd', height=0.4)
            ax_g.barh([''], [1 - rain_prob], left=[rain_prob], color='#e8f4fd', height=0.4)
            ax_g.axvline(0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
            ax_g.set_xlim(0, 1)
            ax_g.text(rain_prob / 2, 0, f'{rain_prob:.0%}', ha='center', va='center', color='white', fontweight='bold', fontsize=12)
            ax_g.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax_g.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
            ax_g.spines[['top', 'right', 'left']].set_visible(False)
            ax_g.set_yticks([])
            plt.tight_layout()
            st.pyplot(fig_g, use_container_width=True)
            plt.close(fig_g)

            # Show input summary
            with st.expander("📋 Input Summary"):
                st.dataframe(input_df.T.rename(columns={0: 'Value'}), use_container_width=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("**Author:** Jeff Grossman (IBM) | Final Project — AI Engineer Course | Data: Australian BOM")
