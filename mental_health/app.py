import sqlite3
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df=pd.read_csv("Teen_Mental_Health_Dataset.csv")
con=sqlite3.connect('Mental_Health.db')
df.to_sql('Teen_Mental_Health',con,if_exists='replace',index=False)
con.close()

DB_FILE ="Mental_Health.db"
TABLE='Teen_Mental_Health'

st.set_page_config(page_title="Teen Mental Health", layout="wide")

@st.cache_data
def load_data():
    con=sqlite3.connect(DB_FILE)
    df=pd.read_sql(f"select * from {TABLE}",con)
    con.close()
    return df
df=load_data()    
original_df=df.copy()

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

st.sidebar.title("Teen Mental Health Analysis") 

module=st.sidebar.radio("Module",['Overview','Social Media Usage','Sleep Duration','Academic Peformance',
                                  'Physical Activity','Social Behaviour','Future Risk Analysis'])

st.sidebar.subheader('Filters')
category=st.sidebar.multiselect('Health Risk Factors',['Social Media Usage','Sleep Duration','Screen Time Before Sleep',
                                                       'Academic Peformance','Physical Activity','Social Behaviour','Stress Level',
                                                       'Anxiety Level','Addiction Level','Depression Level'])

if "Social Media Usage" in category:
    platform = st.sidebar.multiselect(
        "Select Platform",
        ["Instagram", "TikTok", "Both"]
    )
    min_val = float(df["daily_social_media_hours"].min())
    max_val = float(df["daily_social_media_hours"].max())

    hours = st.sidebar.slider(
        "Hours of Social Media Usage",
        min_value=min_val,
        max_value=max_val,
        value=(min_val, max_val),
        step=0.5
    )

    df = df[
        (df["daily_social_media_hours"] >= hours[0]) &
        (df["daily_social_media_hours"] <= hours[1])
    ]

if 'Sleep Duration' in category:
    min_sleep = float(df["sleep_hours"].min())
    max_sleep = float(df["sleep_hours"].max())

    sleep_hours = st.sidebar.slider(
        "Hours of Sleep Duration",
        min_value=min_sleep,
        max_value=max_sleep,
        value=(min_sleep, max_sleep),
        step=0.5
    )

    df = df[
        (df["sleep_hours"] >= sleep_hours[0]) &
        (df["sleep_hours"] <= sleep_hours[1])
    ]  

if 'Screen Time Before Sleep' in category:
    min_usage = float(df["screen_time_before_sleep"].min())
    max_usage = float(df["screen_time_before_sleep"].max())

    phone_usage = st.sidebar.slider(
        "Hours of Screen Time Before Sleep",
        min_value=min_usage,
        max_value=max_usage,
        value=(min_usage,max_usage),
        step=0.5
    )

    df=df[
        (df["screen_time_before_sleep"]>=phone_usage[0]) &
        (df["screen_time_before_sleep"]<=phone_usage[1])
    ]

if "Academic Peformance" in category:
    min_performance = float(df["academic_performance"].min())
    max_performance = float(df["academic_performance"].max())

    academic_perform=st.sidebar.slider(
        "Academic Performance",
        min_value=min_performance,
        max_value=max_performance,
        value=(min_performance,max_performance),
        step=0.5
    )

    df=df[
        (df["academic_performance"]>=academic_perform[0])&
        (df["academic_performance"]<=academic_perform[1])
    ]

if 'Physical Activity' in category:
    min_activity=float(df["physical_activity"].min())
    max_activity=float(df["physical_activity"].max())

    physical_performance=st.sidebar.slider(
        "Physical Activity",
        min_value=min_activity,
        max_value=max_activity,
        value=(min_activity,max_activity),
        step=0.5
    )

    df=df[
        (df["physical_activity"]>=physical_performance[0])&
        (df["physical_activity"]<=physical_performance[1])
    ]

if 'Social Behaviour' in category:

    social_performance = st.sidebar.multiselect(
        "Social Behaviour",
        sorted(df["social_interaction_level"].dropna().unique())
    )

    if social_performance:
        df = df[df["social_interaction_level"].isin(social_performance)]

if 'Stress Level' in category:
    min_stress=int(df['stress_level'].min())
    max_stress=int(df['stress_level'].max())

    stress_level=st.sidebar.slider(
        'Stress Level',
        min_value=min_stress,
        max_value=max_stress,
        value=(min_stress,max_stress)
    )

    df=df[
        (df["stress_level"]>=stress_level[0])&
        (df["stress_level"]<=stress_level[1])
    ]

if 'Anxiety Level' in category:
    min_anxiety=int(df['anxiety_level'].min())
    max_anxiety=int(df['anxiety_level'].max())

    anxiety_level=st.sidebar.slider(
        'Anxienty Level',
        min_value=min_anxiety,
        max_value=max_anxiety,
        value=(min_anxiety,max_anxiety)
    )

    df=df[
        (df["anxiety_level"]>=anxiety_level[0])&
        (df["anxiety_level"]<=anxiety_level[1])
    ]

if 'Addiction Level' in category:
    min_addiction=int(df['addiction_level'].min())
    max_addiction=int(df['addiction_level'].max())

    addiction_level=st.sidebar.slider(
        'Addiction Level',
        min_value=min_addiction,
        max_value=max_addiction,
        value=(min_addiction,max_addiction)
    )

    df=df[
        (df["addiction_level"]>=addiction_level[0])&
        (df["addiction_level"]<=addiction_level[1])
    ]

if 'Depression Level' in category:
    min_depression=int(df['depression_label'].min())
    max_depression=int(df['depression_label'].max())

    depression_level=st.sidebar.slider(
        'Depression Level',
        min_value=min_depression,
        max_value=max_depression,
        value=(min_depression,max_depression)
    )

    df=df[
        (df["depression_label"]>=depression_level[0])&
        (df["depression_label"]<=depression_level[1])
    ]

st.sidebar.subheader('Age Range')
age_min=int(df['age'].min())
age_max=int(df['age'].max())

age_range = st.sidebar.slider('Age Range', age_min, age_max, (age_min, age_max))

filtered_df = df[
    (df["age"] >= age_range[0]) &
    (df["age"] <= age_range[1])
]

gender=st.sidebar.multiselect(
    "Gender",
    sorted(df["gender"].dropna().unique()),
)

if gender:
    filtered_df = filtered_df[filtered_df["gender"].isin(gender)]

ml_df = original_df.copy()  

ml_df = pd.get_dummies(ml_df, drop_first=True)

X = ml_df.drop('depression_label', axis=1)
y = ml_df['depression_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)    
accuracy=accuracy_score(y_test,y_pred)
st.sidebar.write(f"🎯 Model Accuracy: {accuracy:.2f}")


if module=='Overview':
    st.title("Teen Mental Health Overview")
    c1,c2,c3=st.columns(3)
    c1.metric("Total Students",len(df))
    c2.metric("Average Hour Social Media",f"{df['daily_social_media_hours'].mean():.1f}")
    c3.metric("Average Hour Physical Activity",f"{df['physical_activity'].mean():.1f}")

    st.markdown("Dashboard Contains")

    col1,col2=st.columns(2)
    with col1:
        st.markdown("""
- Live Filters (Gender, Health, Depression, Stress)
- Interactive Charts
- Future Risk Analysis               
""")

    with col2:
        st.markdown("""
- Academic Performance
- Addictions 
- Causes Of Mental Health                                        
""")     
        
if module=="Social Media Usage":
    if 'daily_social_media_hours' in filtered_df.columns and "stress_level" in filtered_df.columns:
        st.subheader("📱 Social Media Usage vs Stress Level")
        st.write('📌 Higher social media usage higher the stress')
        sm_stress = filtered_df.groupby("daily_social_media_hours")["stress_level"].mean()
        st.line_chart(sm_stress)
        
if module=='Sleep Duration':
    if 'sleep_hours' in filtered_df.columns and 'stress_level' in filtered_df.columns:
        st.subheader('😴 Sleep Duration vs Stress')
        sm_stress =filtered_df.groupby("sleep_hours")["stress_level"].mean()
        st.line_chart(sm_stress)   

if module=="Academic Peformance":
    if "academic_performance" in filtered_df.columns:
        st.subheader("📚 Academic Performance vs Stress")
        sm_stress=filtered_df.groupby("academic_performance")["stress_level"].mean()
        st.bar_chart(sm_stress)

if module=="Physical Activity":
    if "physical_activity" in filtered_df.columns:
        st.subheader("🏃 Physical Activity vs Stress")
        sm_stress = filtered_df.groupby("physical_activity")["stress_level"].mean()
        st.bar_chart(sm_stress)

if module=="Social Behaviour":
    if "social_interaction_level" in filtered_df.columns:
        st.subheader("🧑‍🤝‍🧑 Social Behaviour vs Count")
        st.bar_chart(filtered_df["social_interaction_level"].value_counts())

if module == 'Future Risk Analysis':

    st.title('🧠 Depression Prediction')

    sm = st.slider('Social Media Usage', 0.0, 10.0, 3.0, step=0.5)
    sleep = st.slider('Sleep Duration', 0.0, 12.0, 7.0, step=0.5)
    physical = st.slider('Physical Activity', 0.0, 10.0, 5.0, step=0.5)
    stress = st.slider('Stress Level', 0, 10, 5, step=1)

    input_df = pd.DataFrame({
        'daily_social_media_hours': [sm],
        'sleep_hours': [sleep],
        'physical_activity': [physical],
        'stress_level': [stress]
    })

    input_df = pd.get_dummies(input_df).reindex(columns=X.columns, fill_value=0)

    prediction = model.predict(input_df)
    prob = model.predict_proba(input_df)[0][1]

    st.write(f"📊 Risk Probability: {prob*100:.2f}%")

    if prob > 0.7:
        st.error("🔴 High Risk of Depression")
    elif prob > 0.4:
        st.warning("🟡 Moderate Risk")
    else:
        st.success("🟢 Low Risk")

        