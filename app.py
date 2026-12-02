import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------
# MomCare | Educational postpartum mental-wellness screening
# Model: RandomForestClassifier trained in the supplied notebook
# ---------------------------------------------------------

st.set_page_config(
    page_title="MomCare | Maternal Wellness",
    page_icon="♡",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("depression_model.pkl")
FEATURES_PATH = Path("model_features.pkl")

# Exact categorical choices represented in the training data.
CATEGORIES = {
    "Gravida": ["Primigravida", "Multigravida"],
    "Female Education": [
        "Uneducated", "Primary", "Middle", "Matric", "Intermediate", "Graduation"
    ],
    "Husband Education": [
        "Uneducated", "Primary", "Middle", "Matric", "Intermediate", "Graduation"
    ],
    "Working Status": ["Housewife", "Working Lady"],
    "Physical Health": ["Healthy", "Disable"],
    "Previous Miscarriage": ["No", "Yes"],
    "Sufficient Money for Basic Needs": ["Yes", "No"],
    "Current Appereance Acceptance": ["Yes", "No"],
    "Family System": ["Nuclear", "Joint"],
    "Male Gender Preference": ["Yes", "No"],
    "Relationship with Mother in-law": ["Good", "Moderate", "Poor"],
}

# These are the nine symptom columns used by the notebook.
PHQ_QUESTIONS = [
    ("phq_interest", "Little interest or pleasure in doing things"),
    ("phq_depressed", "Feeling down, depressed, or hopeless"),
    ("phq_sleep", "Trouble falling or staying asleep, or sleeping too much"),
    ("phq_tired", "Feeling tired or having little energy"),
    ("phq_appetite", "Poor appetite or overeating"),
    ("phq_failure", "Feeling bad about yourself, or that you are a failure"),
    ("phq_concentration", "Trouble concentrating on things"),
    ("phq_slow", "Moving or speaking so slowly that others could have noticed"),
    ("phq_suicidal", "Thoughts that you would be better off dead, or of hurting yourself"),
]

# Theme based on the supplied MomCare screenshots.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

    :root {
        --plum: #6b3d55;
        --plum-dark: #39252f;
        --rose: #c45f83;
        --rose-light: #f7edf0;
        --page: #faf8f7;
        --line: #eadde1;
        --muted: #806e76;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--plum-dark);
    }
    .stApp { background: var(--page); }
    [data-testid="stSidebar"] {
        background: #f5ecef;
        border-right: 1px solid #e6d8dd;
    }
    [data-testid="stSidebar"] > div { padding-top: 2.1rem; }
    .brand-row { display:flex; align-items:center; gap:13px; margin: 3.2rem 0 2.6rem 0; }
    .brand-mark {
        width:48px; height:48px; border-radius:14px; background:var(--plum);
        color:white; display:flex; align-items:center; justify-content:center;
        font-family:'Playfair Display',serif; font-size:22px;
        box-shadow:0 8px 18px #6b3d5525;
    }
    .brand-name { font-family:'Playfair Display',serif; font-size:23px; font-weight:700; color:#573246; line-height:1.1; }
    .brand-sub { font-size:9px; letter-spacing:1.6px; color:#927d86; margin-top:5px; }
    .nav-label, .eyebrow {
        color:var(--rose); font-size:12px; font-weight:800;
        letter-spacing:2.7px; text-transform:uppercase;
    }
    .sidebar-note {
        background:#fbf7f8; border:1px solid #e7d8de; border-radius:17px;
        padding:20px 19px; margin-top:42px; color:#796670;
        box-shadow:0 8px 20px #57324608;
    }
    .sidebar-note h4 { font-family:'Playfair Display',serif; color:#573246; margin:8px 0; font-size:16px; }
    .sidebar-note p { font-size:12px; line-height:1.8; margin:0; }
    .sidebar-foot {
        border-top:1px solid #e3d4da; margin-top:26px; padding-top:24px;
        text-align:center; color:#9a8790; font-size:9px; line-height:1.8; letter-spacing:1px;
    }
    .hero {
        background:#efdee2; border:1px solid #ead5dc; border-radius:27px;
        padding:55px 54px; min-height:420px; margin:12px 0 65px 0;
        display:flex; align-items:center;
        box-shadow:0 22px 55px #5732460b;
    }
    .hero h1 {
        font-family:'Playfair Display',serif; color:#30232a;
        font-size:clamp(38px,4.3vw,62px); line-height:1.14; margin:22px 0;
    }
    .hero h1 em { color:var(--plum); }
    .hero p { color:#705d66; font-size:15px; line-height:1.9; max-width:610px; }
    .hero-photo {
        width:100%; min-height:550px; border-radius:20px;
        background:linear-gradient(0deg,#39252f35,#39252f05),
        url('https://images.unsplash.com/photo-1542385151-efd9000785a0?crop=entropy&cs=tinysrgb&fit=crop&fm=jpg&q=85&w=1400') center/cover;
    }
    .section-heading { text-align:center; margin:0 0 34px 0; }
    .section-heading h2 {
        font-family:'Playfair Display',serif; font-size:34px; color:#30232a;
        margin:13px 0;
    }
    .section-heading p { color:#806e76; font-size:13px; }
    .sign-card {
        background:white; border:1px solid #efdee3; border-radius:19px;
        padding:25px 24px; min-height:190px; box-shadow:0 10px 28px #57324608;
    }
    .sign-icon {
        width:45px; height:45px; display:flex; align-items:center; justify-content:center;
        background:#fbf3f6; color:var(--rose); border-radius:14px; font-size:20px; margin:18px 0;
    }
    .sign-card h3 { font-family:'Playfair Display',serif; font-size:18px; margin:0 0 12px 0; }
    .sign-card p { color:#806e76; font-size:12px; line-height:1.8; margin:0; }
    .reminder {
        background:var(--plum); border-radius:23px; padding:35px 45px;
        color:#f8edf1; margin:58px 0 12px 0; box-shadow:0 18px 35px #57324620;
    }
    .reminder .eyebrow { color:#e8b7c9; }
    .reminder p { font-size:13px; line-height:1.9; margin-bottom:0; }
    .page-title { font-family:'Playfair Display',serif; font-size:48px; color:#30232a; margin:10px 0 42px 0; }
    .info-box {
        background:#f7edf0; border:1px solid #efd9e1; border-left:4px solid var(--rose);
        border-radius:15px; padding:18px 22px; margin-bottom:32px;
        color:#755f69; font-size:13px; line-height:1.8;
    }
    .form-card {
        background:white; border:1px solid #efdee3; border-radius:21px;
        padding:27px 30px 18px 30px; margin:22px 0;
    }
    .form-card h3 { font-family:'Playfair Display',serif; font-size:21px; color:#382831; }
    .form-card .sub { color:#907c86; font-size:12px; margin:0 0 23px 0; }
    .stSelectbox label, .stSlider label { color:#5e4a54 !important; font-weight:700 !important; font-size:12px !important; }
    div[data-baseweb="select"] > div {
        background:#fbfaf9; border:1px solid #e5dadd; border-radius:9px;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background:var(--rose); }
    .stButton > button {
        background:var(--plum); color:white; border:0; border-radius:12px;
        padding:15px 24px; font-weight:700; min-height:54px; width:100%;
        box-shadow:0 10px 20px #57324620;
    }
    .stButton > button:hover { background:#573246; color:white; border:0; }
    .result-card {
        background:#fff; border:1px solid #eadde1; border-radius:20px;
        padding:28px; margin:25px 0; box-shadow:0 12px 30px #5732460a;
    }
    .result-card h2 { font-family:'Playfair Display',serif; color:#39252f; }
    .footer {
        border-top:1px solid #eadde1; margin-top:35px; padding:25px 0;
        text-align:center; color:#9a8790; font-size:11px; letter-spacing:1.2px;
    }
    /* Generate screening estimate button */
    [data-testid="stFormSubmitButton"] button {
        background-color: #6b3d55 !important;
        color: #ffffff !important;
        width: 100% !important;
        height: 56px !important;
        border: none !important;
        border-radius: 12px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        box-shadow: 0 10px 20px #57324620 !important;

        /* Center button text */
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
    }

    /* Keep text white on hover */
    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #573246 !important;
        color: #ffffff !important;
        border: none !important;
    }

    /* Ensure inner text remains white and centered */
    [data-testid="stFormSubmitButton"] button p {
        color: #ffffff !important;
        margin: 0 !important;
        text-align: center !important;
    }
    
    #MainMenu, footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar branding and navigation
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-mark">M</div>
          <div><div class="brand-name">MomCare</div>
          <div class="brand-sub">MATERNAL WELLNESS</div></div>
        </div>
        <div class="nav-label">NAVIGATION</div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", ["Home", "Prediction"], label_visibility="collapsed")
    st.markdown(
        """
        <div class="sidebar-note">
          <div style="font-size:23px;color:#c45f83">♡</div>
          <h4>A gentle reminder</h4>
          <p>You deserve care, support and understanding at every stage of motherhood.</p>
        </div>
        <div class="sidebar-foot">
          EDUCATIONAL SCREENING PROJECT<br>NOT A DIAGNOSTIC TOOL
        </div>
        """,
        unsafe_allow_html=True,
    )

# Load only the already-trained model and its saved training feature order.
@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(FEATURES_PATH)

model, model_features = load_assets()

def show_footer():
    st.markdown(
        '<div class="footer">MOMCARE · MATERNAL WELLNESS PROJECT · FOR EDUCATIONAL AND SCREENING PURPOSES ONLY</div>',
        unsafe_allow_html=True,
    )

if page == "Home":
    st.markdown(
        """
        <div class="hero">
          <div style="width:53%;padding-right:25px">
            <div class="eyebrow">MOMCARE · MATERNAL WELLNESS</div>
            <h1>A little care<br>for the<br><em>mom behind the miracle.</em></h1>
            <p>Motherhood can bring beautiful moments and difficult emotions.
            Your mental well-being matters, too. Learn about postpartum
            depression and explore a supportive screening experience.</p>
          </div>
          <div style="width:47%">
            <div class="hero-photo"></div>
          </div>
        </div>
        <div class="section-heading">
          <div class="eyebrow">LISTEN TO YOURSELF</div>
          <h2>COMMON SIGNS TO BE AWARE OF</h2>
          <p>Experiences vary from person to person. Any concern is worth talking about.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cards = [
        ("☁", "Mood", "Ongoing sadness, hopelessness or frequent crying."),
        ("◐", "Sleep", "Difficulty sleeping or sleeping much more than usual."),
        ("✦", "Energy", "Feeling exhausted or having little energy."),
        ("⌁", "Interest", "Losing interest or pleasure in usual activities."),
    ]
    cols = st.columns(4, gap="large")
    for col, (ico, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="sign-card"><div style="font-size:10px;color:#a58d98;letter-spacing:1px">0{cards.index((ico,title,desc))+1}</div><div class="sign-icon">{ico}</div><h3>{title}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        """
        <div class="reminder">
          <div class="eyebrow">A REMINDER FOR YOU</div>
          <p>This project offers an educational machine-learning screening estimate.
          It cannot diagnose postpartum depression or replace a conversation with
          a qualified healthcare professional.</p>
        </div>
        <p style="text-align:center;color:#9a8790;font-size:12px">
        If you may hurt yourself or someone else, or feel unable to stay safe,
        seek urgent help now. In India, emergency services can be reached at 112.</p>
        """,
        unsafe_allow_html=True,
    )
    show_footer()

else:
    st.markdown('<div class="eyebrow">PRIVATE · EDUCATIONAL · SUPPORTIVE</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Personal screening</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="info-box"><b>ⓘ &nbsp; Before you begin</b><br>
        This is an educational model output, not a medical diagnosis. Please answer
        based on the information requested and discuss concerns with a qualified professional.</div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("momcare_prediction_form"):
        st.markdown(
            '<div class="form-card"><h3>01 &nbsp; Personal and pregnancy information</h3><p class="sub">Tell us a little about your current circumstances.</p>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            gravida = st.selectbox("Gravida", CATEGORIES["Gravida"])
            female_education = st.selectbox("Female education", CATEGORIES["Female Education"])
            physical_health = st.selectbox("Physical health", CATEGORIES["Physical Health"])
            money = st.selectbox("Sufficient money for basic needs", CATEGORIES["Sufficient Money for Basic Needs"])
        with c2:
            working_status = st.selectbox("Working status", CATEGORIES["Working Status"])
            husband_education = st.selectbox("Husband education", CATEGORIES["Husband Education"])
            miscarriage = st.selectbox("Previous miscarriage", CATEGORIES["Previous Miscarriage"])
            appearance = st.selectbox("Current appearance acceptance", CATEGORIES["Current Appereance Acceptance"])
        with c3:
            family_system = st.selectbox("Family system", CATEGORIES["Family System"])
            mother_in_law = st.selectbox("Relationship with mother-in-law", CATEGORIES["Relationship with Mother in-law"])
            gender_preference = st.selectbox("Male gender preference", CATEGORIES["Male Gender Preference"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="form-card"><h3>02 &nbsp; Symptom questionnaire</h3><p class="sub">Choose a score from 0 to 3 for each item, based on how often you have experienced it.</p>',
            unsafe_allow_html=True,
        )
        phq_values = {}
        for start in range(0, len(PHQ_QUESTIONS), 3):
            cols = st.columns(3, gap="large")
            for col, (key, question) in zip(cols, PHQ_QUESTIONS[start:start + 3]):
                with col:
                    phq_values[key] = st.select_slider(
                        question,
                        options=[0, 1, 2, 3],
                        value=0,
                        key=f"slider_{key}",
                    )
        st.markdown(
            '<p style="font-size:11px;color:#927e88">0 = Not at all &nbsp; · &nbsp; 1 = Several days &nbsp; · &nbsp; 2 = More than half the days &nbsp; · &nbsp; 3 = Nearly every day</p></div>',
            unsafe_allow_html=True,
        )

        submitted = st.form_submit_button("Generate screening estimate")

    if submitted:
        if model is None or model_features is None:
            st.error(
                "Model files were not found. Place depression_model.pkl and "
                "model_features.pkl in the same folder as app.py."
            )
        else:
            input_data = {
                "Gravida": gravida,
                "Female Education": female_education,
                "Husband Education": husband_education,
                "Working Status": working_status,
                "Physical Health": physical_health,
                "Previous Miscarriage": miscarriage,
                "Sufficient Money for Basic Needs": money,
                "Current Appereance Acceptance": appearance,
                "Family System": family_system,
                "Male Gender Preference": gender_preference,
                "Relationship with Mother in-law": mother_in_law,
                **phq_values,
            }
            input_df = pd.DataFrame([input_data])

            # Match the notebook's pd.get_dummies(drop_first=True) preprocessing.
            # Explicit category order is essential: a single-row get_dummies call
            # must use the same alphabetical baseline categories as model training.
            for column, choices in CATEGORIES.items():
                input_df[column] = pd.Categorical(
                    input_df[column],
                    categories=sorted(choices),
                )
            encoded = pd.get_dummies(
                input_df,
                columns=list(CATEGORIES.keys()),
                drop_first=True,
            )
            encoded = encoded.reindex(columns=model_features, fill_value=0)
            encoded = encoded.astype(int)

            prediction = model.predict(encoded)[0]
            # st.markdown('<div class="result-card">', unsafe_allow_html=True)
            if str(prediction).strip().lower() == "depressed":
                st.warning(
                    "**DEPRESSED** "
                )
            else:
                st.success(
                    "**NOT DEPRESSED** "
                )
            st.markdown("</div>", unsafe_allow_html=True)

            # with st.expander("Review the information submitted"):
                # st.dataframe(input_df, use_container_width=True, hide_index=True)

    show_footer()
