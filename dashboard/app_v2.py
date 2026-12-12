"""Interactive borrower monitoring dashboard."""
import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dashboard.theme import CUSTOM_CSS, RISK_ORDER, RISK_COLORS, NAVY, TEAL, GREY, PLOTLY_TEMPLATE
from src.v2.scoring import BUNDLE, MUTABLE, bundle, score
import plotly.io as pio
pio.templates['risk']=PLOTLY_TEMPLATE
pio.templates.default='risk'
st.set_page_config(page_title='Behavioural Risk',layout='wide')
st.markdown(f'<style>{CUSTOM_CSS}</style>', unsafe_allow_html=True)
st.sidebar.title('Behavioural Risk')
st.sidebar.caption('Loan monitoring & intervention')
pages=['Borrower Explorer','Risk Explanation','Score a Borrower','What-if','Agent Workflow','Results']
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
if page=='Risk Explanation':
    # ── Deep-dive explanation page: gauge + facts + trajectories + SHAP + narrative ──
    import numpy as np
    st.caption('Select a borrower to see their risk score, 24-month behavioural signals, feature drivers, and plain-language explanation.')
    loan = st.selectbox('Loan ID', df.loan_id.tolist(), format_func=str)
    row = df.loc[df.loan_id == loan].iloc[0]
    tier_val = str(row['tier'])
    pct = float(row['percentile'])
    prob = float(row['risk'])
    tier_color = RISK_COLORS.get(tier_val, TEAL)

    # ── Top row: gauge + borrower facts ──────────────────────────────────────
    top_l, top_r = st.columns([1, 1.35], gap='large')
    with top_l:
        st.markdown('**Relative risk tier** (percentile rank among 5,000 test borrowers)')
        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=pct * 100,
            number={'font': {'color': NAVY, 'size': 24}},
            title={'text': f'<b>{tier_val}</b>', 'font': {'color': tier_color, 'size': 18}},
            gauge={
                'axis': {'range': [0, 100], 'showticklabels': False, 'ticks': ''},
                'bar': {'color': tier_color, 'thickness': .25},
                'bgcolor': 'white', 'borderwidth': 0,
                'steps': [
                    {'range': [0,  25], 'color': '#F1F5F6'},
                    {'range': [25, 50], 'color': '#E9F0EE'},
                    {'range': [50, 75], 'color': '#F7F1DF'},
                    {'range': [75,100], 'color': '#F8EAE5'},
                ],
            }
        ))
        fig.update_layout(height=245, margin={'t':38,'b':4,'l':25,'r':25},
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        st.metric('Predicted default probability', f'{prob:.3f}')
        st.caption('Tier is relative within the 5,000-borrower test cohort.')

    with top_r:
        st.markdown('**Borrower facts**')
        _, _, borrowers, _ = bundle()
        brow = borrowers.loc[loan] if loan in borrowers.index else None
        fields = [('Grade','grade'),('DTI','dti'),('Annual income','annual_inc'),
                  ('Loan amount','loan_amnt'),('Term','term'),('Interest rate','int_rate')]
        cells = []
        for label, key in fields:
            val = brow[key] if brow is not None and key in brow.index else '—'
            if isinstance(val, float) and label in {'Annual income','Loan amount'}:
                val = f'{val:,.0f}'
            elif isinstance(val, float):
                val = f'{val:.2f}'
            else:
                val = str(val)
            cells.append(f'<div class="fact-cell"><span>{label}</span><strong>{val}</strong></div>')
        st.markdown('<div class="facts-grid">' + ''.join(cells) + '</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:10px"><b>Recommended action</b><br>'
                    f'<span style="color:{NAVY};font-size:1rem">{row["recommended_action"]}</span>'
                    f'<br><span style="color:#66708A;font-size:.78rem">{row["rule_id"]} · priority {row["priority"]}</span></div>',
                    unsafe_allow_html=True)

    # ── 24-month trajectories ─────────────────────────────────────────────────
    st.markdown('**24-month behavioural trajectories** — synthetic monthly signals')
    seq = pd.read_parquet(BUNDLE/'sequences.parquet', filters=[('loan_id','=',loan)]).sort_values('month')
    chart_cols = st.columns(3)
    traj_channels = [('Salary delay days','salary_delay_days'),
                     ('Account balance','account_balance'),
                     ('Savings balance','savings_balance'),
                     ('Discretionary spend','discretionary_spend')]
    for i, (label, col) in enumerate(traj_channels):
        with chart_cols[i % 3]:
            if col in seq.columns and not seq.empty:
                fig = go.Figure(go.Scatter(
                    x=seq['month'], y=seq[col], mode='lines',
                    line={'color': TEAL, 'width': 2.4},
                    fill='tozeroy', fillcolor='rgba(2,128,144,.08)',
                    hovertemplate='Month %{x}<br>%{y:,.2f}<extra></extra>'
                ))
                fig.update_layout(title=label, height=205,
                                  margin={'t':42,'b':24,'l':40,'r':10},
                                  xaxis={'title':'Month','dtick':6},
                                  paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    # EMI status heatmap in the remaining slot
    with chart_cols[1]:
        if 'emi_status' in seq.columns and not seq.empty:
            codes = {'on_time': 0, 'delayed': 1, 'missed': 2}
            status = seq['emi_status'].map(codes).fillna(0)
            fig = go.Figure(go.Heatmap(
                z=[status.tolist()], x=seq['month'], y=['EMI status'],
                zmin=0, zmax=2,
                colorscale=[[0, TEAL],[.5,'#F2C14E'],[1,'#D64550']],
                showscale=False,
                text=[seq['emi_status'].astype(str).tolist()],
                hovertemplate='Month %{x}<br>%{text}<extra></extra>'
            ))
            fig.update_layout(title='EMI status', height=205,
                              margin={'t':42,'b':24,'l':40,'r':10},
                              xaxis={'title':'Month','dtick':6},
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    # ── SHAP drivers + narrative ──────────────────────────────────────────────
    dl, dr = st.columns([1, 1], gap='large')
    raw_drivers = row['drivers'] if isinstance(row['drivers'], list) else json.loads(row['drivers'])
    # filter out date-derived features for display
    DATE_DERIVED = {'issue_d','earliest_cr_line','sec_app_earliest_cr_line'}
    display_drivers = [d for d in raw_drivers if d['feature'] not in DATE_DERIVED][:5]

    with dl:
        st.markdown('**Behavioural feature drivers** (SHAP contributions)')
        st.caption('Date-derived features are excluded from display. Red = increases risk, teal = decreases risk.')
        if display_drivers:
            ddf = pd.DataFrame(display_drivers).sort_values('shap_value')
            colors = ['#D64550' if float(v) > 0 else TEAL for v in ddf['shap_value']]
            fig = go.Figure(go.Bar(
                x=ddf['shap_value'], y=ddf['feature'], orientation='h',
                marker_color=colors,
                text=[f'{v:+.3f}' for v in ddf['shap_value']],
                textposition='outside', cliponaxis=False
            ))
            fig.update_layout(height=270, margin={'t':15,'b':35,'l':15,'r':45},
                              xaxis_title='SHAP contribution to risk score',
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        else:
            st.info('No eligible drivers to display.')

    with dr:
        st.markdown('**Why is this borrower at risk?**')
        narrative = row.get('narrative', '')
        top_names = ', '.join(d['feature'] for d in display_drivers[:2]) if display_drivers else 'no eligible features'
        st.markdown(
            f'<div class="quote">'
            f'The borrower is in the <b>{tier_val}</b> risk tier ({pct:.0%} percentile). '
            f'{narrative if narrative else f"Leading model drivers: {top_names}."}'
            f'</div>',
            unsafe_allow_html=True
        )
        # Behavioural feature explanation cards
        st.markdown('<br>', unsafe_allow_html=True)
        FEATURE_EXPLAIN = {
            'salary_delay_trend':  ('Salary delay trend',    'Is the salary arriving progressively later each month? Rising delays signal cash-flow stress.'),
            'salary_stability_idx':('Salary stability',      'How consistent is the monthly income? High volatility suggests unstable employment.'),
            'savings_slope':       ('Savings trend',         'Is the savings balance growing or draining over time? A negative slope is a warning sign.'),
            'savings_volatility':  ('Savings volatility',    'How erratic are the savings movements? High swings indicate financial instability.'),
            'cashflow_compression':('Cashflow compression',  'Did spending spike early then compress? Values >1 are a classic pre-distress pattern.'),
            'emi_stress_count':    ('EMI stress count',      'Total months with a delayed or missed EMI payment. Even one missed payment raises risk sharply.'),
        }
        shown = 0
        for d in display_drivers:
            feat = d['feature']
            if feat in FEATURE_EXPLAIN:
                label, explanation = FEATURE_EXPLAIN[feat]
                direction = '↑ increases risk' if d['shap_value'] > 0 else '↓ decreases risk'
                color = '#D64550' if d['shap_value'] > 0 else TEAL
                st.markdown(
                    f'<div style="border:1px solid #E3E6F0;border-radius:9px;padding:11px 14px;margin:6px 0;background:white">'
                    f'<b style="color:{NAVY}">{label}</b> '
                    f'<span style="color:{color};font-size:.8rem;font-weight:600">{direction}</span><br>'
                    f'<span style="color:#66708A;font-size:.85rem">{explanation}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                shown += 1
        if shown == 0:
            st.caption('No behavioural feature cards available for this borrower.')
elif page=='Borrower Explorer':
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
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.download_button('Export selection',table.to_csv(index=False),'borrowers.csv','text/csv',on_click='ignore')
    if len(filtered):
        loan=st.selectbox('Select borrower to explore',filtered.loan_id.tolist())
        display(score(int(loan),include_counterfactual=True))
        seq=pd.read_parquet(BUNDLE/'sequences.parquet',filters=[('loan_id','=',loan)])
        channels=st.multiselect('Monthly indicators',['savings_balance','account_balance','salary_delay_days','discretionary_spend'],default=['savings_balance'])
        if channels:
            st.plotly_chart(px.line(seq,x='month',y=channels,title='Behavioural history'),use_container_width=True)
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
elif page=='Results':
    names=['static.json','behavioural.json']
    for name in names:
        path=BUNDLE/name
        if not path.exists():
            continue
        st.subheader(name.replace('.json','').replace('_',' ').title())
        result=json.loads(path.read_text())
        if 'roc_auc' in result:
            st.dataframe(pd.DataFrame([{k:result[k] for k in ['roc_auc','pr_auc','precision','recall','f1']}]),hide_index=True)
        else:
            st.json(result,expanded=False)
else:
    st.write('Lending Club loan risk analysis with synthetic monthly behaviour, XGBoost scoring, SHAP explanations and deterministic intervention rules.')
    st.write('Risk tiers use training-cohort score percentiles. Displayed scores are uncalibrated. Threshold selection uses validation data.')
    st.write('Synthetic behaviour uses label-conditioned shock probabilities. Model what-if scenarios require further validation for practical lending use.')
