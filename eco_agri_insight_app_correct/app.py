from __future__ import annotations

from io import BytesIO
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from docx import Document

st.set_page_config(page_title='EcoAgri Insight', page_icon='🌱', layout='wide')

# Patent-aligned engineering parameters
OMEGA = (0.30, 0.30, 0.20, 0.20)
TAU_H, TAU_L = 0.70, 0.40
TH_INTENSITY, TH_A, TH_E = 0.15, 0.10, 0.15
CM_THRESHOLD, RD_THRESHOLD = 0.60, 0.10
N_MAX, L_MAX, T_MAX = 40, 5, 180

DIM_CN = {
    'quality': '商品质量',
    'logistics': '物流服务',
    'price': '性价比',
    'eco_certification': '认证或溯源可信度',
}
CHANNEL_CN = {'strong':'强证据', 'weak':'弱证据', 'undetermined':'不可判定'}
STATE_CN = {
    'Accept':'结果接受',
    'Negation Recalculate':'否定范围重算',
    'Culture Recalculate':'文化语境重算',
    'Attribute Recalculate':'商品属性重算',
    'Intensity Limited':'结论范围限定',
    'Review':'人工复核',
    'Reject':'禁止进入聚合',
    'Undetermined/Block':'不可判定/阻断',
}

ECO = ['有机','绿色认证','认证','溯源','产地','生态养殖','生态种植','散养','无抗','organic','certified','traceable','free-range']
DOUBT = ['怀疑','真假','假的','伪造','不可信','查不到','没有编号','存疑','doubt','fake','unverified','cannot verify']
NEGATION = ['不','没有','未','并非','不是','no ','not ','never']
TURN = ['但是','不过','然而','却','but','however','although','pero','aunque']
POS = ['好','满意','新鲜','可靠','值得','喜欢','完整','excellent','good','fresh','reliable','satisfied','love']
NEG = ['差','失望','坏','不新鲜','慢','贵','破损','骗人','poor','bad','stale','slow','expensive','damaged','fake']
LOGISTICS = ['物流','快递','配送','包装','shipping','delivery','package','courier']
PRICE = ['价格','性价比','贵','便宜','price','value','cost']
QUALITY = ['质量','口感','新鲜','大小','味道','quality','fresh','taste','size']


def has_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(x.lower() in low for x in terms)


def count_any(text: str, terms: list[str]) -> int:
    low = text.lower()
    return sum(low.count(x.lower()) for x in terms)


def infer_dimension(text: str, eco_tag: str) -> str:
    scores = {
        'eco_certification': count_any(text, ECO) + (2 if str(eco_tag).strip() not in ('', '未提供', 'nan') else 0),
        'logistics': count_any(text, LOGISTICS),
        'price': count_any(text, PRICE),
        'quality': count_any(text, QUALITY),
    }
    if max(scores.values()) == 0:
        return 'quality'
    return max(scores, key=scores.get)


def analyse_review(row: pd.Series, idx: int) -> dict:
    text = str(row.get('review', '')).strip()
    market = str(row.get('market', '未知市场')).strip() or '未知市场'
    language = str(row.get('language', 'unknown')).strip() or 'unknown'
    eco_tag = str(row.get('eco_tag', '未提供')).strip() or '未提供'
    stars_raw = row.get('stars', 3)
    try:
        stars = int(float(stars_raw))
    except Exception:
        stars = 3
    stars = min(5, max(1, stars))

    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text)
    length_score = min(len(tokens) / 22, 1.0)
    has_eco = has_any(text, ECO) or eco_tag not in ('未提供', 'nan', '')
    has_doubt = has_any(text, DOUBT)
    has_negation = has_any(text, NEGATION)
    has_turn = has_any(text, TURN)
    pos_n, neg_n = count_any(text, POS), count_any(text, NEG)
    lexical = np.clip((pos_n-neg_n)/max(pos_n+neg_n, 1), -1, 1)
    star_pol = (stars-3)/2

    # two independent engineering paths for the demo
    p_lexical = float(np.clip(0.72*lexical + 0.28*star_pol, -1, 1))
    p_context = float(np.clip(p_lexical + (0.15 if has_turn else 0) - (0.20 if has_negation and p_lexical>0 else 0), -1, 1))

    Ei = float(np.clip(0.34 + 0.45*length_score + (0.12 if has_eco else 0), 0, 1))
    Gi = float(np.clip(0.46 + 0.22*length_score + (0.10 if pos_n+neg_n else -0.12) - (0.08 if has_turn else 0), 0, 1))
    Ai = float(np.clip(0.76 + (0.06 if len(text)>18 else -0.05), 0, 1))
    Ui = float(np.clip(0.08 + (0.20 if has_negation else 0) + (0.18 if has_turn else 0) + (0.30 if has_eco and has_doubt else 0) + (0.18 if np.sign(p_lexical)!=np.sign(star_pol) and stars!=3 else 0), 0, 1))
    Ci = float(np.clip(OMEGA[0]*Ei + OMEGA[1]*Gi + OMEGA[2]*Ai + OMEGA[3]*(1-Ui), 0, 1))
    channel = 'strong' if Ci>=TAU_H else 'weak' if Ci>=TAU_L else 'undetermined'

    dimension = infer_dimension(text, eco_tag)
    overlap = float(np.clip(0.92 - (0.20 if has_turn else 0) - (0.18 if has_negation else 0) - (0.16 if has_doubt else 0), 0.05, 0.99))
    dip = int(np.sign(p_context) != np.sign(p_lexical))
    dis = abs(abs(p_context)-abs(p_lexical))
    dia = 0.18 if (dimension=='eco_certification' and has_doubt) else 0.06
    die = 1-overlap

    if channel == 'undetermined':
        state, automatic, final_polarity = 'Undetermined/Block', False, np.nan
    elif channel == 'weak' and dip==1 and die>=TH_E:
        state, automatic, final_polarity = 'Reject', False, np.nan
    elif dip==0 and dis<TH_INTENSITY and dia<TH_A and die<TH_E:
        state, automatic, final_polarity = 'Accept', True, p_context
    elif dip==1 and has_negation:
        state, automatic, final_polarity = 'Negation Recalculate', True, p_lexical
    elif dip==1 and has_turn:
        state, automatic, final_polarity = 'Culture Recalculate', True, (p_context+p_lexical)/2
    elif dia>=TH_A:
        state, automatic, final_polarity = 'Attribute Recalculate', True, p_context
    elif dip==0 and dis>=TH_INTENSITY and dia<TH_A:
        state, automatic, final_polarity = 'Intensity Limited', True, p_context
    else:
        state, automatic, final_polarity = 'Review', False, np.nan

    if pd.isna(final_polarity):
        sentiment = '不输出'
    elif final_polarity > 0.15:
        sentiment = '正面'
    elif final_polarity < -0.15:
        sentiment = '负面'
    else:
        sentiment = '中性'

    return {
        '序号': idx+1, '评论': text, '市场': market, '语言': language, '星级': stars, '生态农业标签': eco_tag,
        '评价维度': DIM_CN[dimension], '情感结论': sentiment, '情感值': final_polarity,
        'Ei': Ei, 'Gi': Gi, 'Ai': Ai, 'Ui': Ui, 'Ci': Ci, '证据通道': CHANNEL_CN[channel],
        'dip': dip, 'dis': dis, 'dia': dia, 'die': die, '仲裁状态': STATE_CN[state],
        '参与聚合': bool(automatic), '认证真实性存疑': bool(has_eco and has_doubt),
    }


def cm_for_group(g: pd.DataFrame) -> float:
    eligible = g[g['参与聚合']].copy()
    if eligible.empty:
        return 0.0
    N = min(len(eligible)/N_MAX, 1)
    L = min(eligible['语言'].nunique()/L_MAX, 1)
    if 'timestamp' in g.columns:
        T = 1.0
    else:
        T = min(max(len(eligible),1)/T_MAX, 1)
    Q = float(eligible['Ci'].mean())
    V = float(eligible['仲裁状态'].isin(['结果接受','否定范围重算','文化语境重算','商品属性重算']).mean())
    return float(0.2*(N**2 + L**2 + T**2 + Q**2 + V**2))


def build_market_summary(result: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for (market, dim), g in result.groupby(['市场','评价维度'], dropna=False):
        eligible = g[g['参与聚合'] & g['情感值'].notna()]
        mean_sent = float(eligible['情感值'].mean()) if len(eligible) else np.nan
        dominant = '正面' if mean_sent>0.15 else '负面' if mean_sent<-0.15 else '中性/不确定'
        opposite = eligible[(eligible['情感值']*mean_sent)<0] if len(eligible) and not np.isnan(mean_sent) else eligible.iloc[0:0]
        valid_counter = opposite[(opposite['Ci']>=TAU_H) & (opposite['dia']<0.15) & (opposite['die']<0.20)]
        rd = len(valid_counter)/len(eligible) if len(eligible) else 0.0
        cm = cm_for_group(g)
        decision = '限定输出/人工复核' if rd>=RD_THRESHOLD else ('正常输出' if cm>=CM_THRESHOLD else '低置信度，不建议输出强结论')
        rows.append({'市场':market,'评价维度':dim,'评论数':len(g),'参与聚合数':len(eligible),'平均情感值':mean_sent,
                     '主导方向':dominant,'反证密度RD':rd,'市场可信度Cm':cm,'洞察判定':decision})
    return pd.DataFrame(rows)


def generate_insights(summary: pd.DataFrame, result: pd.DataFrame) -> list[str]:
    insights=[]
    usable = summary[summary['洞察判定']=='正常输出'].copy()
    for market, mg in usable.groupby('市场'):
        if mg.empty: continue
        lowest = mg.sort_values('平均情感值').iloc[0]
        highest = mg.sort_values('平均情感值', ascending=False).iloc[0]
        insights.append(f"{market}市场中，消费者对“{highest['评价维度']}”的反馈相对最好；“{lowest['评价维度']}”是更需优先改善的方面。")
    risk = result[result['认证真实性存疑']]
    if len(risk):
        top_market = risk['市场'].value_counts().index[0]
        insights.append(f"共发现{len(risk)}条认证或溯源真实性存疑评论，主要集中在{top_market}市场，建议核查认证编号展示、溯源码可访问性及产地证明信息。")
    blocked = (~result['参与聚合']).sum()
    if blocked:
        insights.append(f"有{blocked}条评论因证据不足、双路径冲突或需要复核而未直接参与聚合，报告已避免把这些评论强行转化为市场结论。")
    if not insights:
        insights.append('当前数据量或可信度不足，暂不建议输出强市场结论；建议补充更多市场、语言和时间跨度的评论。')
    return insights


def make_excel(result: pd.DataFrame, summary: pd.DataFrame, insights: list[str]) -> bytes:
    bio=BytesIO()
    with pd.ExcelWriter(bio, engine='openpyxl') as writer:
        result.to_excel(writer, index=False, sheet_name='评论分析明细')
        summary.to_excel(writer, index=False, sheet_name='跨市场洞察')
        pd.DataFrame({'消费洞察':insights}).to_excel(writer, index=False, sheet_name='报告摘要')
    return bio.getvalue()


def make_word(summary: pd.DataFrame, insights: list[str], result: pd.DataFrame) -> bytes:
    doc=Document()
    doc.add_heading('跨境生态农业产品多语言评论消费洞察报告', 0)
    doc.add_paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}")
    doc.add_heading('一、数据概况', level=1)
    doc.add_paragraph(f"共分析{len(result)}条评论，涉及{result['市场'].nunique()}个市场、{result['语言'].nunique()}种语言。")
    doc.add_heading('二、主要消费洞察', level=1)
    for x in insights:
        doc.add_paragraph(x, style='List Bullet')
    doc.add_heading('三、跨市场维度结果', level=1)
    for _, r in summary.iterrows():
        doc.add_paragraph(f"{r['市场']}—{r['评价维度']}：主导方向为{r['主导方向']}，Cm={r['市场可信度Cm']:.3f}，RD={r['反证密度RD']:.3f}，判定：{r['洞察判定']}。")
    doc.add_heading('四、说明', level=1)
    doc.add_paragraph('本App依据专利流程组织评论级证据分流、双路径分歧仲裁、反证确认与市场级可信度判定。当前文本特征抽取采用轻量规则工程实现，适合作为专利业务流程演示，不等同于真实部署模型的准确率认证。')
    bio=BytesIO(); doc.save(bio); return bio.getvalue()


st.markdown("""
<div style='padding:1.2rem 1.4rem;border-radius:16px;background:#eef8ef;border:1px solid #d7ead8'>
<h1 style='margin:0'>🌱 EcoAgri Insight</h1>
<p style='margin:.4rem 0 0'>跨境生态农业产品多语言评论分析与消费洞察报告系统</p>
</div>
""", unsafe_allow_html=True)

st.info('主流程：上传评论文件 → 自动分析 → 跨市场比较 → 可信度判定 → 下载消费洞察报告。消融实验不进入本App业务流程。')

sample = pd.DataFrame([
    ['鸡蛋很新鲜，散养标识清楚，溯源码可以查询。','CN','zh',5,'生态养殖/产地溯源'],
    ['Fresh eggs, but the organic certificate cannot be verified.','US','en',2,'有机认证'],
    ['包装破损，配送太慢，但产品本身不错。','SEA','zh',3,'生态养殖'],
    ['Good value and fresh taste.','EU','en',5,'绿色认证'],
], columns=['review','market','language','stars','eco_tag'])

with st.sidebar:
    st.header('使用步骤')
    st.write('1. 下载示例文件')
    st.write('2. 按相同列名整理评论')
    st.write('3. 上传 CSV 或 Excel')
    st.write('4. 点击“开始分析”')
    st.write('5. 下载 Word/Excel 报告')
    st.download_button('下载示例CSV', sample.to_csv(index=False).encode('utf-8-sig'), 'eco_reviews_sample.csv', 'text/csv', use_container_width=True)

uploaded = st.file_uploader('上传评论文件（CSV或Excel）', type=['csv','xlsx'])
if uploaded:
    try:
        df = pd.read_csv(uploaded) if uploaded.name.lower().endswith('.csv') else pd.read_excel(uploaded)
    except Exception as exc:
        st.error(f'文件读取失败：{exc}')
        st.stop()
else:
    df = sample.copy()
    st.caption('当前显示示例数据。上传你的文件后会自动替换。')

st.subheader('数据预览')
st.dataframe(df.head(20), use_container_width=True, hide_index=True)

required=['review']
if any(c not in df.columns for c in required):
    st.error('文件必须包含 review 列。建议同时包含 market、language、stars、eco_tag。')
    st.stop()

if st.button('🚀 开始分析并生成消费洞察报告', type='primary', use_container_width=True):
    with st.spinner('正在执行评论级证据分流、双路径仲裁、跨市场聚合和可信度判定……'):
        result=pd.DataFrame([analyse_review(row, i) for i, (_, row) in enumerate(df.iterrows())])
        summary=build_market_summary(result)
        insights=generate_insights(summary, result)
        st.session_state['result']=result
        st.session_state['summary']=summary
        st.session_state['insights']=insights

if 'result' in st.session_state:
    result=st.session_state['result']; summary=st.session_state['summary']; insights=st.session_state['insights']
    st.success('分析完成。')
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric('评论总数', len(result)); c2.metric('市场数', result['市场'].nunique()); c3.metric('语言数', result['语言'].nunique())
    c4.metric('参与聚合率', f"{result['参与聚合'].mean():.1%}"); c5.metric('认证存疑评论', int(result['认证真实性存疑'].sum()))

    tabs=st.tabs(['消费洞察报告','跨市场比较','评论分析明细','下载报告'])
    with tabs[0]:
        st.subheader('自动生成的消费洞察')
        for x in insights: st.markdown(f'- {x}')
        st.subheader('建议优先查看的风险评论')
        risk=result[(result['情感结论']=='负面') | result['认证真实性存疑'] | (~result['参与聚合'])]
        st.dataframe(risk[['评论','市场','评价维度','情感结论','Ci','证据通道','仲裁状态','认证真实性存疑']], use_container_width=True, hide_index=True)
    with tabs[1]:
        st.dataframe(summary, use_container_width=True, hide_index=True)
        chart=summary.pivot_table(index='市场', columns='评价维度', values='平均情感值', aggfunc='mean')
        st.bar_chart(chart)
        st.caption('仅当RD低于阈值且Cm达到阈值时，系统才建议正常输出强市场结论。')
    with tabs[2]:
        st.dataframe(result, use_container_width=True, hide_index=True)
    with tabs[3]:
        st.download_button('下载完整Excel分析结果', make_excel(result,summary,insights), 'EcoAgri_Insight_Report.xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', use_container_width=True)
        st.download_button('下载Word消费洞察报告', make_word(summary,insights,result), 'EcoAgri_Consumer_Insight_Report.docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document', use_container_width=True)
        st.download_button('下载CSV评论明细', result.to_csv(index=False).encode('utf-8-sig'), 'EcoAgri_Review_Detail.csv', 'text/csv', use_container_width=True)
