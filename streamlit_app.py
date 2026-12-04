import pandas as pd
import streamlit as st
from application.web_runtime import ROOT, load_verified, predict_profile, read_json

st.set_page_config(page_title="HR Insight AI",page_icon="📊",layout="wide")
st.markdown("""<style>
.block-container{max-width:1200px;padding-top:2rem}
[data-testid="stMetric"]{border:1px solid #64748b55;border-radius:12px;padding:16px}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def initialize():
    return load_verified()

st.title("HR Insight AI")
st.caption("Workforce analytics & employee attrition | MSc AI & ML · East West University")
st.info("Educational demonstration using fictional employee data. Not for hiring, dismissal or other employment decisions.")
try:
    data, schema, models, evaluations, manifest = initialize()
except Exception as exc:
    st.error("Model verification failed. Predictions are disabled.")
    st.code(str(exc))
    st.stop()

st.sidebar.success("Artifact hashes and original holdout metrics matched")
page=st.sidebar.radio("Explore",["Overview","Analytics","Prediction lab","Model comparison","Research findings","Verification"])
final=evaluations["Logistic Regression"]["metrics"]
if page=="Overview":
    for col,label,value in zip(st.columns(4),["Employee records","Algorithms","Holdout accuracy","Attrition recall"],[f"{len(data):,}",3,f"{final['Accuracy']:.2%}",f"{final['Recall']:.2%}"]):
        col.metric(label,value)
    st.subheader("From data to inference")
    st.write("IBM HR dataset → stratified split → preprocessing pipeline → training and validation → saved models → verified inference.")
    st.write("The original optimized Logistic Regression is the selected model. Its low recall is a significant limitation: most attrition cases were missed on the holdout set.")
    st.image(str(ROOT/"visualizations/04_Dashboard/hr_analytics_dashboard.png"),caption="Original project dashboard")
elif page=="Analytics":
    st.subheader("Explore the fictional workforce")
    a,b=st.columns(2)
    with a:
        st.bar_chart(data["Attrition"].value_counts())
        st.caption("Employee counts by attrition label")
    with b:
        st.bar_chart(data.groupby("OverTime")["Attrition"].apply(lambda s:s.eq("Yes").mean()*100))
        st.caption("Attrition rate (%) by overtime")
    a,b=st.columns(2)
    with a:
        st.bar_chart(data.groupby("Department")["Attrition"].apply(lambda s:s.eq("Yes").mean()*100))
        st.caption("Attrition rate (%) by department")
    with b:
        st.bar_chart(data.groupby("Attrition")["MonthlyIncome"].median())
        st.caption("Median monthly income by label")
elif page=="Prediction lab":
    st.subheader("Compare three saved models")
    st.write("Use a fictional profile only. Defaults come from the original input schema. All 27 features are required; the output scores are not validated calibrated probabilities.")
    with st.form("profile"):
        cols=st.columns(3)
        profile={}
        for i,(name,spec) in enumerate(schema.items()):
            with cols[i%3]:
                if spec["type"]=="categorical":
                    profile[name]=st.selectbox(name,spec["options"],index=spec["options"].index(spec["default"]))
                else:
                    typ=int if spec["integer"] else float
                    profile[name]=st.number_input(name,min_value=typ(spec["minimum"]),max_value=typ(spec["maximum"]),value=typ(spec["default"]))
        submitted=st.form_submit_button("Compare predictions",type="primary")
    if submitted:
        try:
            result=predict_profile(profile,schema,models)
            st.dataframe(result.style.format({"Attrition score":"{:.2%}","Retained score":"{:.2%}"}),hide_index=True,use_container_width=True)
            st.bar_chart(result.set_index("Model")[["Attrition score","Retained score"]])
        except ValueError as exc:
            st.warning(str(exc))
elif page=="Model comparison":
    st.subheader("Recomputed holdout evaluation")
    st.caption("All three saved optimized models evaluated on the same 294 held-out records. No fitting is performed.")
    table=pd.DataFrame({name:v["metrics"] for name,v in evaluations.items()}).T
    st.dataframe(table.style.format("{:.4f}"),use_container_width=True)
    st.bar_chart(table[["Accuracy","Recall","F1-score","ROC-AUC"]])
    name=st.selectbox("Confusion matrix",list(models))
    st.dataframe(pd.DataFrame(evaluations[name]["matrix"],index=["Actual retained","Actual attrition"],columns=["Predicted retained","Predicted attrition"]))
    st.caption("The original model was selected using training-set cross-validation, not these holdout comparisons.")
elif page=="Research findings":
    st.subheader("Overtime and attrition")
    st.dataframe(pd.crosstab(data["OverTime"],data["Attrition"]))
    st.dataframe(pd.read_csv(ROOT/"results/hypothesis_test.csv"),hide_index=True)
    st.write("The exploratory Pearson chi-square test indicates an association, not causation. The fictional dataset, class imbalance, low recall, lack of external validation and lack of probability calibration limit interpretation.")
    st.image(str(ROOT/"visualizations/03_Model_Performance/roc_pr_curves.png"),caption="Original selected-model evaluation")
else:
    st.subheader("Verification and reproducibility")
    st.success("All eight artifact hashes matched; all eight original final-model metrics and four confusion-matrix counts matched at startup.")
    st.dataframe(pd.DataFrame([{"Artifact":p,"SHA-256":v} for p,v in manifest.items()]),hide_index=True,use_container_width=True)
    st.json(read_json("docs/reproducibility.json"),expanded=False)
    st.write("Checksums establish artifact identity, not historical training provenance. Holdout reproduction verifies the behavior of the loaded model on the reconstructed split. No model is retrained by this app.")
st.sidebar.markdown("[Source repository](https://github.com/saifur033/HR-Insight-AI)")
