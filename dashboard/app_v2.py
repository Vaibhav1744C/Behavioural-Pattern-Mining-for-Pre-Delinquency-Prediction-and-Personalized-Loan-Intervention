"""Interactive borrower monitoring dashboard."""
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.express as px
import streamlit as st
from dashboard.theme import CUSTOM_CSS, RISK_ORDER, PLOTLY_TEMPLATE
from src.v2.scoring import BUNDLE, MUTABLE, bundle, score
import plotly.io as pio
pio.templates['risk']=PLOTLY_TEMPLATE
pio.templates.default='risk'
st.set_page_config(page_title='Behavioural Risk',layout='wide')
st.markdown(f'<style>{CUSTOM_CSS}</style>', unsafe_allow_html=True)
st.sidebar.title('Behavioural Risk')
st.sidebar.caption('Loan monitoring & intervention')
pages=['Borrower Explorer','Portfolio','Score a Borrower','What-if','Agent Workflow','Results','Experiments','MLOps','Methodology and Limitations']
page=st.sidebar.radio('Navigate',pages)
st.sidebar.caption('Research environment · Synthetic behavioural data')
st.title(page)
@st.cache_data
def data():
    return pd.read_parquet(BUNDLE/'explorer_5k.parquet')
df=data()
def select(key):
    return st.selectbox('Borrower ID',df.loan_id.tolist(),key=key)
def display(result):
    cols=st.columns(3)
    cols[0].metric('Risk score',f"{result['risk']:.1%}")
    cols[1].metric('Risk tier',result['tier'])
    cols[2].metric('Priority',result['priority'])
    st.write(result['recommended_action'])
    drivers=pd.DataFrame(result['drivers'])
    st.plotly_chart(px.bar(drivers,x='shap_value',y='feature',orientation='h',title='Risk drivers'),width='stretch')
    cf=result.get('what_would_help')
    if cf:
        with st.expander('Suggested feature changes',expanded=cf['found']):
            if cf['found']:
                st.dataframe(pd.DataFrame(cf['changes']).T)
                st.metric('Scenario score',f"{cf['new_score']:.1%}")
            else:
                st.info(cf.get('reason','No candidate found within the search bounds.'))
            st.caption('Scenario estimates reflect model behaviour. Causal benefits have not been evaluated.')
if page in ['Borrower Explorer','Portfolio']:
    cols=st.columns(3)
    cols[0].metric('Borrowers',f'{len(df):,}')
    cols[1].metric('High-risk borrowers',f'{df.tier.isin(["High","Very High"]).sum():,}')
    cols[2].metric('Average risk score',f'{df.risk.mean():.1%}')
    search=st.text_input('Search borrower ID')
    tiers=st.multiselect('Risk tiers',RISK_ORDER,default=RISK_ORDER)
    actions=st.multiselect('Recommended actions',sorted(df.recommended_action.unique()))
    limits=st.slider('Risk score range',0.0,1.0,(0.0,1.0),step=.01)
    filtered=df[df.tier.isin(tiers)&df.risk.between(*limits)]
    if search:
        filtered=filtered[filtered.loan_id.astype(str).str.contains(search,regex=False)]
    if actions:
        filtered=filtered[filtered.recommended_action.isin(actions)]
    st.caption(f'{len(filtered):,} matching borrowers')
    table=filtered[['loan_id','risk','tier','recommended_action','rule_id']]
    st.dataframe(table,hide_index=True,width='stretch')
    st.download_button('Export selection',table.to_csv(index=False),'borrowers.csv','text/csv',on_click='ignore')
    if len(filtered):
        if page=='Portfolio':
            st.plotly_chart(px.histogram(filtered,x='risk',color='tier',nbins=30,title='Score distribution'),width='stretch')
        else:
            loan=st.selectbox('Borrower ID',filtered.loan_id.tolist())
            display(score(int(loan),include_counterfactual=True))
            seq=pd.read_parquet(BUNDLE/'sequences.parquet',filters=[('loan_id','=',loan)])
            channels=st.multiselect('Monthly indicators',['savings_balance','account_balance','salary_delay_days','discretionary_spend'],default=['savings_balance'])
            if channels:
                st.plotly_chart(px.line(seq,x='month',y=channels,title='Behavioural history'),width='stretch')
elif page in ['Score a Borrower','What-if']:
    loan=select('scoring')
    _,schema,borrowers,_=bundle()
    raw=json.loads(borrowers.loc[[loan],schema['raw_columns']].to_json(orient='records'))[0]
    if page=='What-if':
        base=score(int(loan))
        st.caption(f"Current score {base['risk']:.1%} · {base['tier']}")
        for feature in MUTABLE:
            lo,hi=schema['bounds'][feature]
            current=float(raw[feature])
            if feature=='emi_stress_count':
                raw[feature]=st.slider(feature,0,int(raw['seq_len']),int(current),key=f'{loan}_{feature}')
            else:
                raw[feature]=st.slider(feature,float(min(lo,current)),float(max(hi,current,lo+.001)),current,key=f'{loan}_{feature}')
        display(score(features=raw,include_counterfactual=True))
    else:
        result_key = f'score_result_{loan}'
        if st.button('Score selected borrower', key='score_selected'):
            with st.spinner('Calculating borrower risk…'):
                st.session_state[result_key] = score(int(loan), include_counterfactual=True)
        with st.expander('Edit borrower inputs'):
            with st.form(f'borrower_inputs_{loan}'):
                edited = st.data_editor(pd.DataFrame([raw]), hide_index=True, width='stretch',
                                        key=f'editor_{loan}')
                submitted = st.form_submit_button('Score edited inputs')
            if submitted:
                try:
                    features = json.loads(edited.to_json(orient='records'))[0]
                    with st.spinner('Calculating updated risk…'):
                        st.session_state[result_key] = score(features=features, include_counterfactual=True)
                except (ValueError, KeyError) as error:
                    st.error(str(error))
        if result_key in st.session_state:
            display(st.session_state[result_key])
        st.download_button('Download input template', pd.DataFrame([raw]).to_csv(index=False),
                           'template.csv', 'text/csv', on_click='ignore')
        upload = st.file_uploader('Import borrower CSV', type='csv', key='borrower_csv')
        if upload is not None:
            import hashlib
            fingerprint = hashlib.sha256(upload.getvalue()).hexdigest()
            batch_key = f'batch_results_{fingerprint}'
            if st.button('Score imported borrowers', key='score_import'):
                try:
                    rows = pd.read_csv(upload)
                    if rows.empty or len(rows) > 100:
                        raise ValueError('Upload between 1 and 100 borrowers per batch.')
                    with st.spinner('Scoring imported borrowers…'):
                        records = json.loads(rows.to_json(orient='records'))
                        st.session_state[batch_key] = pd.DataFrame([score(features=r) for r in records])
                except (ValueError, KeyError, pd.errors.ParserError) as error:
                    st.error(str(error))
            if batch_key in st.session_state:
                results = st.session_state[batch_key]
                st.dataframe(results[['risk','tier','recommended_action','rule_id']], hide_index=True)
                st.download_button('Export scores', results.to_csv(index=False), 'scores.csv',
                                   'text/csv', on_click='ignore')

elif page=='Agent Workflow':
    loan=select('workflow')
    result=score(int(loan),include_counterfactual=True)
    tabs=st.tabs(['Behaviour','Risk','Explanation','Intervention'])
    with tabs[0]:
        _,schema,borrowers,_=bundle()
        st.dataframe(borrowers.loc[[loan],MUTABLE].T)
    with tabs[1]:
        st.metric('Risk score',f"{result['risk']:.1%}")
        st.write(result['tier'])
    with tabs[2]:
        st.dataframe(pd.DataFrame(result['drivers']),hide_index=True)
    with tabs[3]:
        st.write(result['recommended_action'])
        st.caption(result['rule_id'])
        display(result)
elif page in ['Results','Experiments']:
    names=['static.json','behavioural.json'] if page=='Results' else ['sensitivity.csv','ablation.csv','calibration.json','faithfulness.json']
    for name in names:
        path=BUNDLE/name
        if not path.exists():
            continue
        st.subheader(name.replace('.json','').replace('.csv','').replace('_',' ').title())
        if path.suffix=='.csv':
            values=pd.read_csv(path)
            if 'gap' in values:
                metric=st.selectbox('Performance metric',['lift','roc_auc','pr_auc'])
                st.plotly_chart(px.line(values,x='gap',y=metric,markers=True),width='stretch')
            st.dataframe(values,hide_index=True,width='stretch')
        else:
            result=json.loads(path.read_text())
            if 'roc_auc' in result:
                st.dataframe(pd.DataFrame([{k:result[k] for k in ['roc_auc','pr_auc','precision','recall','f1']}]),hide_index=True)
            else:
                st.json(result,expanded=False)
elif page=='MLOps':
    for name in ['registry.json','drift.json']:
        path=BUNDLE/name
        st.subheader('Model registry' if name=='registry.json' else 'Distribution monitoring')
        if path.exists():
            result=json.loads(path.read_text())
            if isinstance(result,dict) and 'features' in result:
                values=pd.DataFrame(result['features'])
                flagged=st.checkbox('Show flagged features only')
                st.dataframe(values[values.flag] if flagged else values,hide_index=True)
            else:
                st.json(result,expanded=False)
        else:
            st.info('Registry information is currently unavailable.')
else:
    st.write('Lending Club loan risk analysis with synthetic monthly behaviour, XGBoost scoring, SHAP explanations and deterministic intervention rules.')
    st.write('Risk tiers use training-cohort score percentiles. Displayed scores are uncalibrated. Threshold selection uses validation data.')
    st.write('Synthetic behaviour uses label-conditioned shock probabilities. Model what-if scenarios require further validation for practical lending use.')
    with st.expander('Evaluation and data audit'):
        path=BUNDLE/'metric_mismatches.csv'
        if path.exists():
            st.dataframe(pd.read_csv(path),hide_index=True)
