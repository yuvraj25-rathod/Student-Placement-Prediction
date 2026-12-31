import streamlit as st
import joblib
import pandas as pd 

model=joblib.load("PLacement.pkl")

st.set_page_config(page_title="EduPlacement Analytics",page_icon="🎓",layout="wide")
st.title("🎓📚 Student Placement Prediction & Career Analytics Using Machine Learning")


st.sidebar.image("Student Placement Prediction Logo.png", use_container_width=True)
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Wel-Come",["🏠 Home" ,"🎯 Check Placement Possibility","📖 About"])

#=====================================================================================
def predi(uploaded_file):
  if uploaded_file is not None:
          df=pd.read_csv(uploaded_file)
          st.success("File Uploade Successfully..............!")
          
          X=df[["Degree","Department","Specialization","CGPA","Attendance_Percent","Backlogs","Internships_Completed","Projects_Completed","Certifications","Aptitude_Score","Technical_Score","Coding_Score","Communication_Score"]]
          
          X= pd.get_dummies(
              X,
        columns=['Degree', 'Department', 'Specialization'],
          dtype=int
  )         
          X = X.reindex(
      columns=model.feature_names_in_,
      fill_value=0
  )
  
  
          pre = model.predict(X)
  
          df['Placement_Status'] = pre
  
          df['Placement_Status'] = df['Placement_Status'].replace({
      0: "NOT Placed",
      1: "Placed"
  })
  
          
        
          st.dataframe(df)
          
          

#=====================================================================================
if page=="🏠 Home":
  st.header("Wel-Come to Predicting Student Career Success with AI.")
  st.header("✨ Key Features of Our Placement Prediction System")
  st.subheader("🎓 Student Placement Prediction")
  st.subheader("📊 Academic Performance Analysis")
  st.subheader("💻 Technical Skills Evaluation")
  st.subheader("📁 CSV & Excel Dataset Upload")
  st.subheader("🤖 Machine Learning-Based Prediction")
  st.subheader("✅ Placed & Not Placed Results")
  st.subheader("🎯 Our Project Objective")
  

#=========================================
elif page=="🎯 Check Placement Possibility":
    st.header("🎓 Check Your Placement Probability of Students")
    soure=st.selectbox("Select Data Source",['Excel File','CSV File'])
    if soure=="CSV File":
     uploaded_file=st.file_uploader("Upload CSV File",type=['CSV'])
     predi(uploaded_file)
    elif soure=="Excel File":
         uploaded_file=st.file_uploader("Upload CSV File",type=['xlxs'])
         predi(uploaded_file)
    else:
        st.error("Use file option")

#======================================================================
elif page == "📖 About":

    st.header("📖 About Our Project")

    st.markdown("""
    # 🎓 Student Placement Prediction & Career Analytics

    ### An Intelligent Machine Learning-Based Student Placement Prediction System

    Student Placement Prediction is a Machine Learning-based
    application designed to predict student placement outcomes
    by analyzing academic performance, technical skills,
    professional experience and other important factors.

    The system uses student data and a trained classification
    model to predict whether a student is likely to get placed
    or not.

    It aims to make placement analysis easier, faster and
    more systematic.
    """)

    st.divider()

    # 1. PROJECT INTRODUCTION

    st.subheader("📌 1. Project Introduction")

    st.write("""
    Student placement is an important part of the educational
    journey. Many factors influence whether a student gets
    selected during campus recruitment.

    These factors include academic performance, communication
    skills, coding knowledge, technical skills, internships,
    projects and certifications.

    This project applies Machine Learning techniques to
    historical student information to identify patterns
    associated with placement outcomes.

    By analyzing these factors, the system generates
    placement predictions for new student records.
    """)

    st.divider()

    # 2. PROJECT OBJECTIVES

    st.subheader("🎯 2. Project Objectives")

    st.markdown("""
    - Predict student placement status using Machine Learning.
    - Analyze academic and technical performance.
    - Identify factors associated with placement outcomes.
    - Automate placement prediction for multiple students.
    - Reduce manual effort in student placement analysis.
    - Provide an easy-to-use prediction interface.
    - Support data-driven educational and career analysis.
    """)

    st.divider()

    # 3. MACHINE LEARNING ALGORITHMS

    st.subheader("🤖 3. Machine Learning Algorithms")

    st.markdown("""
    ### A. Random Forest Classifier

    Random Forest is a supervised Machine Learning algorithm
    used for classification and regression problems.

    It works by creating multiple Decision Trees during
    the training process. Each tree makes its own prediction,
    and the final classification is generally determined
    through majority voting.

    **Working Process:**

    1. Multiple Decision Trees are created.
    2. Each tree learns patterns from training data.
    3. Every tree generates an individual prediction.
    4. Predictions are combined.
    5. The final class is selected through majority voting.

    **Application in This Project:**

    Random Forest can classify students into two categories:

    - Class 0: Not Placed
    - Class 1: Placed

    ### B. Self-Training Classifier

    Self-Training is a semi-supervised Machine Learning
    technique.

    It can use both labelled and unlabelled datasets.

    The model initially learns from labelled data.
    It then predicts labels for unlabelled records
    and uses sufficiently confident predictions
    as pseudo-labels for further training.

    **Working Process:**

    1. Start with labelled student records.
    2. Train the base classification model.
    3. Predict labels for unlabelled records.
    4. Select predictions based on confidence.
    5. Add selected pseudo-labelled records to training data.
    6. Repeat the process until the stopping condition is met.

    **Application in This Project:**

    Self-Training can help utilize additional student
    records when their actual placement labels are unavailable.

    ### C. Supervised Learning

    Supervised Learning trains a model using labelled
    historical data.

    In this project, the target variable is Placement Status.

    ### D. Binary Classification

    This project focuses on binary classification because
    the model predicts one of two possible outcomes:

    - Placed
    - Not Placed
    """)

    st.divider()

    # 4. DATASET

    st.subheader("📊 4. Dataset Description")

    st.write("""
    The dataset contains student academic, professional
    and skill-related information.

    The application uses 13 input features for prediction.
    """)

    st.markdown("""
    **Academic Information**

    - Degree
    - Department
    - Specialization
    - CGPA
    - Attendance Percentage
    - Backlogs

    **Professional Information**

    - Internships Completed
    - Projects Completed
    - Certifications

    **Skill Assessment**

    - Aptitude Score
    - Technical Score
    - Coding Score
    - Communication Score

    **Target Variable**

    - Placement Status
    """)

    st.divider()

    # 5. DATA PREPROCESSING

    st.subheader("⚙️ 5. Data Preprocessing Techniques")

    st.markdown("""
    ### A. Label Encoding

    Label Encoding converts categorical labels into
    numerical values so that Machine Learning algorithms
    can process them.

    ### B. One-Hot Encoding

    Categorical features such as Degree, Department
    and Specialization are converted into separate
    numerical columns.

    ### C. Standard Scaling

    StandardScaler transforms numerical features
    to have a mean of approximately zero and
    a standard deviation of approximately one.

    This helps standardize features with different
    numerical ranges.

    ### D. Train-Test Split

    The dataset is divided into two parts:

    - Training Data: Used to train the model.
    - Testing Data: Used to evaluate its performance.

    This helps assess how well the trained model
    performs on unseen records.
    """)

    st.divider()

    # 6. MODEL EVALUATION

    st.subheader("📈 6. Model Evaluation")

    st.markdown("""
The Machine Learning model is evaluated using
classification performance metrics.

### 🎯 Model Accuracy: 77%

The model achieved an accuracy of **77%** on the
evaluation dataset.

This means the model correctly classified
approximately 77 out of every 100 student records.

### Evaluation Metrics

**Accuracy:** Measures the overall correctness
of model predictions.

  
**Confusion Matrix:** Shows correct and incorrect
predictions for both placement categories.
""")

    st.divider()

    # 7. WORKING PROCESS

    st.subheader("🔄 7. System Working Process")

    st.markdown("""
    1. User opens the Streamlit application.
    2. User navigates to Check Placement Possibility.
    3. User uploads a student dataset.
    4. The system reads student records using Pandas.
    5. Required input features are selected.
    6. Categorical data is converted into numerical format.
    7. Input features are aligned with the trained model.
    8. The trained model generates placement predictions.
    9. Results are converted into readable placement labels.
    10. Final predictions are displayed in a table.
    """)

    st.divider()

    # 8. TECHNOLOGIES

    st.subheader("🛠️ 8. Technologies and Libraries Used")

    st.markdown("""
    | Technology | Purpose |
    |---|---|
    | Python | Main programming language |
    | Pandas | Data handling and manipulation |
    | Scikit-learn | Machine Learning algorithms |
    | Random Forest | Classification |
    | Self-Training | Semi-supervised learning |
    | StandardScaler | Feature standardization |
    | LabelEncoder | Label encoding |
    | Streamlit | Web application interface |
    | Joblib | Model saving and loading |
    """)

    st.divider()

    # 9. APPLICATION FEATURES

    st.subheader("✨ 9. Main Application Features")

    st.markdown("""
    - Machine Learning-based placement prediction.
    - Bulk student dataset processing.
    - Academic performance analysis.
    - Technical and professional skill evaluation.
    - Automatic data preprocessing.
    - Placed and Not Placed classification.
    - Tabular prediction results.
    - User-friendly Streamlit interface.
    """)

    st.divider()

    # 10. BENEFITS

    st.subheader("🌟 10. Benefits of the Project")

    st.markdown("""
    - Automates student placement classification.
    - Saves time in analyzing student records.
    - Processes multiple student records together.
    - Supports data-driven placement analysis.
    - Helps understand academic and professional factors.
    - Provides quick and organized prediction results.
    """)

    
    st.divider()

    # DEVELOPER

    st.subheader("👨‍💻 Project Developer")

    st.markdown("""
**Developer Name:** Yuvraj Rathod

**Project Name:** Student Placement Prediction & Career Analytics

**Project Domain:** Data Science & Machine Learning

**Developed Using:** Python, Scikit-learn, Pandas and Streamlit
""")
