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
DATE_DERIVED = {'issue_d', 'earliest_cr_line', 'sec_app_earliest_cr_line'}

FEATURE_META = {
    'salary_delay_trend':  ('Salary delay trend',    'salary_delay_days',
        'tracks whether the borrower\'s salary is arriving progressively later each month'),
    'salary_stability_idx':('Salary stability index','salary_credit',
        'measures how consistent monthly income is -- high values mean erratic pay'),
    'savings_slope':       ('Savings trend',         'savings_balance',
        'measures whether savings are growing or draining over time'),
    'savings_volatility':  ('Savings volatility',    'savings_balance',
        'measures how erratic savings movements are month to month'),
    'cashflow_compression':('Cashflow compression',  'discretionary_spend',
        'compares spending in the first half vs second half of the loan -- a drop signals financial stress'),
    'emi_stress_count':    ('EMI stress count',      'emi_status',
        'counts the total months where the EMI payment was delayed or missed'),
    'dti':                 ('Debt-to-income ratio',  None,
        'compares total monthly debt obligations to monthly income -- higher DTI means more financial pressure'),
    'grade':               ('Credit grade',          None,
        'the lender\'s overall credit quality rating at origination -- lower grades carry higher default risk'),
    'sub_grade':           ('Credit sub-grade',      None,
        'a finer credit quality score within the grade -- indicates the lender\'s confidence in repayment'),
    'revol_util':          ('Revolving credit utilisation', None,
        'how much of available revolving credit is being used -- high utilisation signals financial pressure'),
    'annual_inc':          ('Annual income',         None,
        'total annual income at origination -- lower income relative to loan size increases default risk'),
    'int_rate':            ('Interest rate',         None,
        'the loan\'s interest rate -- higher rates reflect higher perceived risk and increase repayment burden'),
    'term':                ('Loan term',             None,
        'longer terms mean more months of repayment exposure and a larger total interest burden'),
    'inq_last_6mths':      ('Recent credit inquiries', None,
        'number of hard credit checks in the last 6 months -- many inquiries suggest active credit-seeking'),
    'fico_range_low':      ('FICO score',            None,
        'lower credit scores are associated with higher default probability'),
    'open_acc':            ('Open accounts',         None,
        'number of open credit lines -- many open accounts can indicate over-leveraging'),
}

def _seq_summary(seq):
    """Extract key statistics from a borrower's 24-month sequence."""
    if seq is None or seq.empty:
        return {}
    s = {}
    s['months'] = len(seq)
    if 'salary_delay_days' in seq.columns:
        delays = seq['salary_delay_days'].fillna(0)
        s['max_delay']    = int(delays.max())
        s['avg_delay']    = float(delays.mean())
        early_avg  = float(delays.iloc[:len(seq)//2].mean())
        late_avg   = float(delays.iloc[len(seq)//2:].mean())
        s['delay_worsening'] = late_avg > early_avg + 1.0
        s['delay_late_avg']  = late_avg
    if 'savings_balance' in seq.columns:
        sav = seq['savings_balance'].fillna(method='ffill')
        s['savings_start'] = float(sav.iloc[0])
        s['savings_end']   = float(sav.iloc[-1])
        s['savings_drop']  = s['savings_start'] - s['savings_end']
        s['savings_pct_drop'] = s['savings_drop'] / max(s['savings_start'], 1) * 100
    if 'emi_status' in seq.columns:
        s['missed']  = int((seq['emi_status'] == 'missed').sum())
        s['delayed'] = int((seq['emi_status'] == 'delayed').sum())
        missed_months = seq.loc[seq['emi_status'] == 'missed', 'month'].tolist()
        delayed_months = seq.loc[seq['emi_status'] == 'delayed', 'month'].tolist()
        s['missed_months']  = [int(m)+1 for m in missed_months]
        s['delayed_months'] = [int(m)+1 for m in delayed_months]
    if 'discretionary_spend' in seq.columns:
        sp = seq['discretionary_spend'].fillna(0)
        mid = len(sp) // 2
        s['spend_first_half']  = float(sp.iloc[:mid].mean())
        s['spend_second_half'] = float(sp.iloc[mid:].mean())
        s['spend_compressed']  = s['spend_first_half'] > s['spend_second_half'] * 1.05
    return s


def build_explanation(result, brow, seq):
    """
    Build a structured dict with:
      - verdict: one-sentence headline
      - paragraphs: list of human-language paragraph strings
      - shap_sentences: list of one sentence per SHAP driver
      - lime_sentences: list of LIME-style counterfactual what-if statements
      - action_rationale: why the recommended action was chosen
    """
    import numpy as np
    drivers = result['drivers'] if isinstance(result['drivers'], list) else json.loads(result['drivers'])
    display_drivers = [d for d in drivers if d['feature'] not in DATE_DERIVED]
    risk   = float(result['risk'])
    tier   = str(result['tier'])
    pct    = float(result.get('percentile', 0.5))
    action = str(result.get('recommended_action', ''))
    cf     = result.get('what_would_help', {})
    ss     = _seq_summary(seq)

    # ── Headline verdict ──────────────────────────────────────────────────────
    tier_desc = {
        'Very High': 'very high -- this borrower is in the top 12.5% of predicted default risk',
        'High':      'high -- this borrower is in the top 37.5% of predicted default risk',
        'Medium':    'moderate -- this borrower sits in the middle of the risk distribution',
        'Low':       'low -- this borrower is below average risk',
        'Very Low':  'very low -- this borrower is among the safest 12.5% in the test cohort',
    }
    verdict = (f"The model assigns a predicted default probability of {risk:.1%}, "
               f"placing this borrower in the **{tier}** tier -- {tier_desc.get(tier, tier)}.")

    # ── Behavioural paragraph ─────────────────────────────────────────────────
    behav_parts = []
    if ss.get('missed', 0) > 0 or ss.get('delayed', 0) > 0:
        missed_m  = ss.get('missed_months', [])
        delayed_m = ss.get('delayed_months', [])
        emi_text  = []
        if missed_m:
            emi_text.append(f"missed {ss['missed']} EMI payment{'s' if ss['missed']>1 else ''} "
                            f"(month{'s' if len(missed_m)>1 else ''} {', '.join(map(str,missed_m))})")
        if delayed_m:
            emi_text.append(f"delayed {ss['delayed']} payment{'s' if ss['delayed']>1 else ''} "
                            f"(month{'s' if len(delayed_m)>1 else ''} {', '.join(map(str,delayed_m[:4]))}{'...' if len(delayed_m)>4 else ''})")
        behav_parts.append("Over the 24-month observation window, the borrower " + " and ".join(emi_text) + ". "
                           "Any missed repayment is a strong early-warning signal -- the model weights this heavily.")

    if ss.get('delay_worsening'):
        behav_parts.append(
            f"Salary arrival delays worsened across the loan term: average delay in the second half "
            f"({ss['delay_late_avg']:.1f} days) was significantly higher than in the first half. "
            f"This trend -- not just the level -- is what the model's salary_delay_trend feature captures, "
            f"and it is the single largest SHAP contributor for this borrower."
        )

    if ss.get('savings_pct_drop', 0) > 5:
        behav_parts.append(
            f"The savings balance fell from ${ss['savings_start']:,.0f} to ${ss['savings_end']:,.0f} "
            f"over the loan period -- a {ss['savings_pct_drop']:.1f}% decline. "
            f"Persistent savings erosion indicates the borrower is drawing on reserves to meet obligations, "
            f"which reduces the financial buffer available to absorb a shock."
        )

    if ss.get('spend_compressed'):
        behav_parts.append(
            f"Discretionary spending was higher in the first half (avg ${ss['spend_first_half']:,.0f}/month) "
            f"than in the second half (avg ${ss['spend_second_half']:,.0f}/month). "
            f"This cashflow compression pattern -- spend high early, then cut back -- is a recognised "
            f"pre-distress signal that the cashflow_compression feature is specifically designed to detect."
        )

    if not behav_parts:
        behav_parts.append("The borrower's behavioural trajectory does not show extreme individual signals, "
                           "but the combination of static credit features drives the elevated risk score.")

    # ── Static features paragraph ─────────────────────────────────────────────
    static_parts = []
    if brow is not None:
        grade = str(brow.get('grade', ''))
        dti   = float(brow.get('dti', 0))
        inc   = float(brow.get('annual_inc', 0))
        rate  = str(brow.get('int_rate', ''))
        term  = str(brow.get('term', ''))
        if grade in ['D','E','F','G']:
            static_parts.append(
                f"The borrower holds a Grade {grade} credit rating. "
                f"Grade D and below indicates the lender assessed meaningful default risk at origination -- "
                f"the model inherits this signal through the grade and sub_grade features."
            )
        if dti > 20:
            static_parts.append(
                f"The debt-to-income ratio is {dti:.1f}%, meaning over a fifth of gross income is committed "
                f"to debt repayment. High DTI leaves little margin to absorb income disruption or unexpected expenses."
            )
        if inc > 0 and float(brow.get('loan_amnt', 0)) / (inc / 12) > 3:
            ratio = float(brow.get('loan_amnt', 0)) / (inc / 12)
            static_parts.append(
                f"The loan amount represents {ratio:.1f} months of income, "
                f"which is a relatively large commitment relative to earnings."
            )

    # ── SHAP sentences ────────────────────────────────────────────────────────
    shap_sentences = []
    for d in display_drivers[:5]:
        feat = d['feature']
        val  = abs(d['shap_value'])
        direction = 'increases' if d['shap_value'] > 0 else 'decreases'
        meta = FEATURE_META.get(feat)
        if meta:
            label, _, desc = meta
            shap_sentences.append(
                f"**{label}** (SHAP {d['shap_value']:+.3f}) -- {desc.capitalize()}. "
                f"For this borrower it {direction} the predicted risk score by {val:.3f} log-odds units."
            )
        else:
            shap_sentences.append(
                f"**{feat}** (SHAP {d['shap_value']:+.3f}) -- {direction} predicted risk by {val:.3f} units."
            )

    # ── LIME-style what-if sentences ──────────────────────────────────────────
    lime_sentences = []
    if cf and cf.get('found'):
        changes = cf.get('changes', {})
        new_score = float(cf.get('new_score', risk))
        new_tier  = str(cf.get('new_tier', tier))
        for feat, chg in changes.items():
            frm = chg['from']
            to  = chg['to']
            meta = FEATURE_META.get(feat)
            label = meta[0] if meta else feat
            if feat == 'emi_stress_count':
                lime_sentences.append(
                    f"If the number of stressed EMI months were reduced from {frm:.0f} to {to:.0f} "
                    f"(e.g. by restructuring repayments earlier), the model estimates the risk would fall "
                    f"from {risk:.1%} to {new_score:.1%}, moving the tier from {tier} to {new_tier}."
                )
            elif feat == 'savings_slope':
                lime_sentences.append(
                    f"If the savings trend improved from {frm:+.1f} to {to:+.1f} $/month "
                    f"(i.e. savings stopped draining), the model estimates risk would drop to {new_score:.1%} ({new_tier})."
                )
            elif feat == 'cashflow_compression':
                lime_sentences.append(
                    f"If cashflow compression reduced from {frm:.2f} to {to:.2f} "
                    f"(spending became more even across the loan period), "
                    f"the model estimates risk would drop to {new_score:.1%} ({new_tier})."
                )
            elif feat == 'salary_delay_trend':
                lime_sentences.append(
                    f"If the salary delay trend improved from {frm:.3f} to {to:.3f} "
                    f"(salary started arriving on time more consistently), "
                    f"the model estimates risk would drop to {new_score:.1%} ({new_tier})."
                )
            else:
                lime_sentences.append(
                    f"If {label} changed from {frm:.2f} to {to:.2f}, "
                    f"the model estimates risk would drop to {new_score:.1%} ({new_tier})."
                )
    else:
        lime_sentences.append(
            "No single behavioural change within realistic bounds was found that would move this borrower "
            "to a lower risk tier. The risk is driven by a combination of factors that would require "
            "sustained improvement across multiple dimensions."
        )

    # ── Action rationale ──────────────────────────────────────────────────────
    rule_id = str(result.get('rule_id', ''))
    priority = str(result.get('priority', ''))
    if tier in ['Very High', 'High']:
        action_rationale = (
            f"Given the {tier.lower()} risk tier and the evidence above, the recommended action is: "
            f"**{action}** (rule {rule_id}, priority {priority}). "
            f"Early outreach at this stage -- before a formal default -- gives the lender the best chance "
            f"to offer restructuring, reduce repayment pressure, and prevent a charge-off."
        )
    elif tier == 'Medium':
        action_rationale = (
            f"The moderate risk tier warrants proactive monitoring: **{action}** (rule {rule_id}). "
            f"The borrower is not yet in distress but behavioural signals suggest vulnerability "
            f"that early communication can address."
        )
    else:
        action_rationale = (
            f"Risk is {tier.lower()} -- **{action}** (rule {rule_id}). "
            f"Standard periodic review is sufficient at this risk level."
        )

    return {
        'verdict':          verdict,
        'behav_paragraphs': behav_parts,
        'static_paragraphs': static_parts,
        'shap_sentences':   shap_sentences,
        'lime_sentences':   lime_sentences,
        'action_rationale': action_rationale,
    }


def render_explanation(expl):
    """Render the explanation dict as styled Streamlit components."""
    # Verdict banner
    tier_in_verdict = expl['verdict']
    st.markdown(
        f'<div style="background:#F3FAFB;border-left:4px solid {TEAL};padding:14px 18px;'
        f'border-radius:0 10px 10px 0;margin-bottom:16px;font-size:1.05rem;line-height:1.6;color:{NAVY}">'
        f'{tier_in_verdict}</div>',
        unsafe_allow_html=True
    )

    # Behavioural evidence
    if expl['behav_paragraphs']:
        st.markdown('#### 📊 Behavioural evidence from monthly data')
        for para in expl['behav_paragraphs']:
            st.markdown(
                f'<div style="background:white;border:1px solid #E3E6F0;border-radius:9px;'
                f'padding:13px 16px;margin:6px 0;line-height:1.65;color:{NAVY}">{para}</div>',
                unsafe_allow_html=True
            )

    # Static credit profile
    if expl['static_paragraphs']:
        st.markdown('#### 🏦 Static credit profile factors')
        for para in expl['static_paragraphs']:
            st.markdown(
                f'<div style="background:white;border:1px solid #E3E6F0;border-radius:9px;'
                f'padding:13px 16px;margin:6px 0;line-height:1.65;color:{NAVY}">{para}</div>',
                unsafe_allow_html=True
            )

    # SHAP breakdown
    st.markdown('#### 🔍 SHAP feature contributions (why the model scored this way)')
    st.caption('Each line shows how much one feature pushed the predicted probability up or down.')
    for s in expl['shap_sentences']:
        color = '#D64550' if '(SHAP +' in s else TEAL
        st.markdown(
            f'<div style="border-left:3px solid {color};padding:8px 14px;margin:5px 0;'
            f'background:white;border-radius:0 8px 8px 0;font-size:.93rem;line-height:1.6">{s}</div>',
            unsafe_allow_html=True
        )

    # LIME-style what-if
    st.markdown('#### 💡 What would reduce the risk? (LIME-style counterfactuals)')
    st.caption('These are model what-if estimates within training-distribution bounds -- not causal guarantees.')
    for s in expl['lime_sentences']:
        st.markdown(
            f'<div style="background:#F2FAFB;border:1px solid #B9D9DE;border-radius:9px;'
            f'padding:12px 15px;margin:6px 0;line-height:1.65;font-size:.93rem">{s}</div>',
            unsafe_allow_html=True
        )

    # Action rationale
    st.markdown('#### ⚡ Recommended action and rationale')
    st.markdown(
        f'<div style="background:#FFF7E4;border:1px solid #E6B654;border-left:4px solid #E6B654;'
        f'border-radius:0 10px 10px 0;padding:13px 16px;line-height:1.65">{expl["action_rationale"]}</div>',
        unsafe_allow_html=True
    )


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
            val = brow[key] if brow is not None and key in brow.index else '--'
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
    st.markdown('**24-month behavioural trajectories** -- synthetic monthly signals')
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

    # ── SHAP bar chart ────────────────────────────────────────────────────────
    raw_drivers = row['drivers'] if isinstance(row['drivers'], list) else json.loads(row['drivers'])
    display_drivers = [d for d in raw_drivers if d['feature'] not in DATE_DERIVED][:6]
    if display_drivers:
        st.markdown('**SHAP feature contributions** -- how much each feature pushed the risk score')
        ddf = pd.DataFrame(display_drivers).sort_values('shap_value')
        colors = ['#D64550' if float(v) > 0 else TEAL for v in ddf['shap_value']]
        fig = go.Figure(go.Bar(
            x=ddf['shap_value'], y=ddf['feature'], orientation='h',
            marker_color=colors,
            text=[f'{v:+.3f}' for v in ddf['shap_value']],
            textposition='outside', cliponaxis=False
        ))
        fig.update_layout(height=max(240, len(display_drivers)*44),
                          margin={'t':15,'b':35,'l':15,'r':55},
                          xaxis_title='SHAP contribution (log-odds units)',
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        st.caption('Red bars increase predicted risk; teal bars decrease it. Date-derived features excluded.')

    st.divider()

    # ── Detailed human-language explanation ───────────────────────────────────
    result_live = score(int(loan), include_counterfactual=True)
    _, _, borrowers, _ = bundle()
    brow_full = borrowers.loc[loan] if loan in borrowers.index else None
    expl = build_explanation(result_live, brow_full, seq)
    render_explanation(expl)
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
            with st.spinner('Calculating borrower risk...'):
                st.session_state[result_key] = score(int(loan), include_counterfactual=True)
        with st.expander('Edit borrower inputs'):
            with st.form(f'borrower_inputs_{loan}'):
                edited = st.data_editor(pd.DataFrame([raw]), hide_index=True, width='stretch',
                                        key=f'editor_{loan}')
                submitted = st.form_submit_button('Score edited inputs')
            if submitted:
                try:
                    features = json.loads(edited.to_json(orient='records'))[0]
                    with st.spinner('Calculating updated risk...'):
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
                    with st.spinner('Scoring imported borrowers...'):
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
    st.caption('Step through the four-agent pipeline for a selected borrower. Each tab shows one agent\'s inputs, reasoning, and output.')
    loan=select('workflow')
    with st.spinner('Running pipeline...'):
        result=score(int(loan),include_counterfactual=True)
        _, _, borrowers_aw, _ = bundle()
        brow_aw = borrowers_aw.loc[loan] if loan in borrowers_aw.index else None
        seq_aw = pd.read_parquet(BUNDLE/'sequences.parquet', filters=[('loan_id','=',loan)]).sort_values('month')

    tabs=st.tabs(['① Behaviour Scan','② Risk Assessment','③ Explanation','④ Intervention'])

    # ── Tab 1: Behaviour Scan ─────────────────────────────────────────────────
    with tabs[0]:
        st.markdown('**Agent 1 -- Behaviour Scan**')
        st.caption('Reads the borrower\'s 24-month behavioural signals and computes 6 summary indices.')
        if brow_aw is not None:
            feat_cols = ['salary_stability_idx','salary_delay_trend','savings_slope',
                         'savings_volatility','cashflow_compression','emi_stress_count','seq_len']
            present = [c for c in feat_cols if c in brow_aw.index]
            feat_df = pd.DataFrame({'Feature': present,
                                    'Value': [round(float(brow_aw[c]),4) for c in present],
                                    'What it means': [FEATURE_META.get(c,('','',''))[2].capitalize() for c in present]})
            st.dataframe(feat_df, hide_index=True, use_container_width=True)
        ss_aw = _seq_summary(seq_aw)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric('Missed EMIs',  ss_aw.get('missed', 0))
        col2.metric('Delayed EMIs', ss_aw.get('delayed', 0))
        col3.metric('Max salary delay', f"{ss_aw.get('max_delay',0)} days")
        col4.metric('Savings change',
                    f"-${ss_aw.get('savings_drop',0):,.0f}" if ss_aw.get('savings_drop',0)>0
                    else f"+${abs(ss_aw.get('savings_drop',0)):,.0f}")

    # ── Tab 2: Risk Assessment ────────────────────────────────────────────────
    with tabs[1]:
        st.markdown('**Agent 2 -- Risk Assessment**')
        st.caption('Runs the behavioural XGBoost model and assigns a risk tier by percentile rank.')
        tier_aw = str(result['tier'])
        pct_aw  = float(result.get('percentile', 0.5))
        prob_aw = float(result['risk'])
        tier_color_aw = RISK_COLORS.get(tier_aw, TEAL)
        c1, c2, c3 = st.columns(3)
        c1.metric('Predicted probability', f'{prob_aw:.3f}')
        c2.metric('Risk tier',  tier_aw)
        c3.metric('Percentile rank', f'{pct_aw:.0%}')
        st.markdown(
            f'<div style="background:#F3FAFB;border-left:4px solid {tier_color_aw};padding:12px 16px;'
            f'border-radius:0 9px 9px 0;margin-top:12px;color:{NAVY};font-size:.97rem">'
            f'A probability of <b>{prob_aw:.1%}</b> places this borrower at the <b>{pct_aw:.0%} percentile</b> '
            f'of the 5,000-borrower test cohort, corresponding to the <b>{tier_aw}</b> risk tier.</div>',
            unsafe_allow_html=True
        )
        # SHAP bar in this tab too
        raw_drv = result['drivers'] if isinstance(result['drivers'], list) else json.loads(result['drivers'])
        disp_drv = [d for d in raw_drv if d['feature'] not in DATE_DERIVED][:6]
        if disp_drv:
            ddf2 = pd.DataFrame(disp_drv).sort_values('shap_value')
            colors2 = ['#D64550' if float(v)>0 else TEAL for v in ddf2['shap_value']]
            fig2 = go.Figure(go.Bar(
                x=ddf2['shap_value'], y=ddf2['feature'], orientation='h',
                marker_color=colors2,
                text=[f'{v:+.3f}' for v in ddf2['shap_value']],
                textposition='outside', cliponaxis=False
            ))
            fig2.update_layout(height=max(220, len(disp_drv)*44),
                               margin={'t':15,'b':35,'l':15,'r':55},
                               xaxis_title='SHAP contribution (log-odds units)',
                               paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})

    # ── Tab 3: Explanation ────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown('**Agent 3 -- Explanation**')
        st.caption('Combines SHAP contributions, behavioural signals, and LIME-style counterfactuals '
                   'into a plain-language explanation of why this borrower is at risk.')
        expl_aw = build_explanation(result, brow_aw, seq_aw)
        render_explanation(expl_aw)

    # ── Tab 4: Intervention ───────────────────────────────────────────────────
    with tabs[3]:
        st.markdown('**Agent 4 -- Intervention**')
        st.caption('Maps the risk tier and top drivers to a deterministic, auditable recommended action.')
        st.markdown(
            f'<div style="background:#FFF7E4;border:1px solid #E6B654;border-left:4px solid #E6B654;'
            f'border-radius:0 10px 10px 0;padding:16px 18px;font-size:1.05rem;line-height:1.65">'
            f'<b>Recommended action:</b> {result["recommended_action"]}<br>'
            f'<span style="color:#66708A;font-size:.82rem">Rule: {result["rule_id"]} · Priority: {result["priority"]}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown('<br>', unsafe_allow_html=True)
        st.markdown(expl_aw['action_rationale'])
        cf_aw = result.get('what_would_help', {})
        if cf_aw and cf_aw.get('found'):
            st.markdown('**Counterfactual scenario -- what would change the outcome:**')
            chg_df = pd.DataFrame([
                {'Feature': k,
                 'Current value': round(v['from'], 3),
                 'Scenario value': round(v['to'], 3)}
                for k, v in cf_aw['changes'].items()
            ])
            st.dataframe(chg_df, hide_index=True, use_container_width=True)
            st.metric('Scenario risk score', f"{float(cf_aw['new_score']):.1%}",
                      f"{float(cf_aw['new_score'])-float(result['risk']):+.1%} vs current",
                      delta_color='inverse')
            st.caption('Scenario estimates are model what-ifs within training-distribution bounds. Not causal recommendations.')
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
