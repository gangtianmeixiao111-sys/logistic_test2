"""Standalone Streamlit interface for the frozen binary study."""
from html import escape
import json
from pathlib import Path
import string
import math
import streamlit as st
from predict import REGRESSION, predict, explain, nomogram, sigmoid

st.set_page_config(page_title="个体风险计算器 · Risk calculator", page_icon=":material/monitor_heart:", layout="wide")


@st.cache_resource(max_entries=2)
def read_model(stamp):
    return json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))


def html(v):
    return escape(str(v))


def label(text):
    # Escape Markdown punctuation only. CJK punctuation must stay untouched.
    return "".join(("\\" + c) if c in string.punctuation else c for c in text)


def msg(zh, english):
    return english if en else zh


def pct(p):
    if 0 < p < .00005:
        return "&lt;0.01%"
    if .99995 <= p < 1:
        return "&gt;99.99%"
    return f"{p:.2%}"


def num(n):
    return f"{n:.6g}"


def display(f, v):
    value = str(v) if "levels" in f else format(float(v),".12g")
    return html(value) + (' ' + html(f['unit']) if f.get('unit') else '')


# Named containers keep app-specific styling scoped to this calculator.
st.html("""
<style>
/* Keep Streamlit's native top clearance for its fixed toolbar at every width. */
[data-testid=stMainBlockContainer]{max-width:1200px;padding-inline:2rem;padding-bottom:3rem}
.st-key-controls,.st-key-report,.st-key-detail{
 background:#fff;border:1px solid #dfe7ef;box-shadow:0 3px 12px #173d6012;
 border-radius:20px;padding:1.3rem 1.5rem;min-width:0}
.st-key-report{padding:0;overflow:hidden}
.st-key-controls [data-testid=stWidgetLabel] p{font-weight:600;color:#244766}
.st-key-controls [data-testid=stColumn]{min-width:0}
.st-key-controls [data-testid=stButton] button{min-height:2.75rem}
.st-key-controls [data-testid=stButton] button[kind=tertiary]{min-height:1.9rem}
.st-key-controls [data-testid=stNumberInput] input{font-variant-numeric:tabular-nums}
.clinical{color:#183952;font-family:"Segoe UI","Microsoft YaHei",sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere;line-height:1.48}
.clinical .mini{font-size:.84rem;color:#557085;line-height:1.6}
.clinical .brand{display:flex;align-items:center;gap:14px}
.clinical .logo{background:#183e61;border-radius:15px;display:grid;place-items:center;
 width:54px;height:54px;flex:none}
.clinical .logo span{background:#9ce5df;width:68%;height:64%;
 clip-path:polygon(0 49%,23% 49%,37% 12%,54% 75%,67% 33%,77% 49%,100% 49%,100% 56%,73% 56%,68% 47%,53% 97%,36% 34%,27% 56%,0 56%)}
.clinical .title{font-size:clamp(1.48rem,2.6vw,1.95rem);line-height:1.3;
 font-weight:750;letter-spacing:.01em;color:#163b5c}
.clinical .lead{font-size:1.13rem;line-height:1.45;font-weight:670;color:#193e60}
.clinical .badge{font-size:.8rem;display:inline-block;border-radius:20px;padding:4px 12px;
 font-weight:600;background:#e4f4f1;color:#136763}
.clinical .between{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.clinical .hero{background:linear-gradient(115deg,#153551,#1e5077 75%,#246883);
 color:#fff;padding:1.4rem 1.6rem;position:relative;overflow:hidden}
.clinical .hero .mini{color:#dbe8f2}
.clinical .hero .big{font-size:clamp(2rem,4.2vw,3.15rem);font-weight:650;line-height:1.45;letter-spacing:-.028em}
.clinical .hero .badge{background:#ffffff20;color:white;border:1px solid #ffffff40}
.clinical .panel{padding:1.3rem 1.55rem}
.clinical .ruler{height:9px;border-radius:6px;position:relative;background:#e7edf3;margin:21px 7px 13px}
.clinical .dot{background:#fff;display:block;border:4px solid #164164;border-radius:50%;height:19px;width:19px;
 position:absolute;top:50%;transform:translate(-50%,-50%);box-shadow:0 1px 5px #062d4b33}
.clinical .band{display:flex;font-size:.86rem;align-items:center;gap:10px;padding:6px 8px;border-radius:7px}
.clinical .band i{width:9px;height:9px;display:inline-block;flex:none;border-radius:50%}
.clinical .band b{margin-left:auto;font-weight:500}
.clinical .rule{margin-top:14px;padding-top:14px;border-top:1px solid #e5ecf1}
.clinical .topline{display:flex;flex-wrap:wrap;align-items:center;gap:18px;background:#f3f7fa;
 padding:12px 16px;border-radius:12px;color:#315475;font-size:.9rem}
.clinical .topline strong{font-size:1.15rem;color:#163a5b;margin-left:6px}
.clinical .row{display:grid;grid-template-columns:minmax(120px,21%) 1fr minmax(80px,12%);
 align-items:center;gap:25px;padding:12px 0;border-bottom:1px solid #ecf0f4;font-size:.93rem}
.clinical .score{text-align:right;font-weight:650;color:#17486e;overflow-wrap:anywhere}
.clinical .scale{position:relative;margin:0 8px;height:46px}
.clinical .axis{background:#738fa1;position:absolute;top:12px;height:1.5px;left:0}
.clinical .tick{position:absolute;top:9px;height:9px;border-left:1px solid #627f96}
.clinical .ticklabel{font-family:"Times New Roman",SimSun,serif;font-size:15px;white-space:nowrap;
 position:absolute;top:22px;color:#284966;transform:translateX(-50%)}
.clinical .scale .dot{width:13px;height:13px;border-width:2px;background:#0d8886;border-color:white;
 box-shadow:0 0 0 1px #0d8886;top:13px}
.clinical .bar{height:23px;position:relative;margin:0 8px}
.clinical .bar span{position:absolute;top:0;bottom:0}
.clinical .bar .join{border-right:1px dashed #8d9baa;position:absolute;top:100%;height:48px}
.clinical .bar .ref{border-left:1px dashed #adbfcb;position:absolute;top:-13px;bottom:-13px}
.clinical .wide{overflow-x:auto}
.clinical table{border-collapse:collapse;width:100%;font:16px/1.5 "Times New Roman",SimSun,serif}
.clinical td,.clinical th{padding:9px 12px;border:0;border-bottom:1px solid #e0e9f0;text-align:right}
.clinical th{background:#eff5f9;color:#12395b}
.clinical td:first-child,.clinical th:first-child{text-align:left}
@media(max-width:760px){
 [data-testid=stMainBlockContainer]{padding-inline:.88rem;padding-bottom:2rem}
 .st-key-controls,.st-key-detail{padding:1rem}
 .clinical .row{grid-template-columns:1fr auto;gap:4px}
 .clinical .row .scale,.clinical .row .bar{grid-area:2/1/3/3;margin:0 20px}
 .clinical .bar .join{display:none}
 .clinical .topline{gap:6px 14px}
 .clinical .brand{gap:10px}
 .clinical .logo{height:43px;width:43px}
 .clinical .hero,.clinical .panel{padding:1.2rem}
 .clinical .ticklabel{font-size:13px}
}
@media(max-width:520px){
 .st-key-controls [data-testid=stHorizontalBlock] > [data-testid=stColumn]{width:100%;flex:1 1 100%}
}
</style>
""")


def paint(body):
    st.html(f'<div class="clinical">{body}</div>')


def panel(p, model, cuts):
    title = msg("预测事件概率", "Predicted event probability")
    empty = p is None
    summary = msg("待计算", "Ready") if empty else pct(p)
    if not empty and cuts and any((p >= c) != (float(f"{p*100:.2f}") >= c*100) for c in cuts.values()):
        summary = f"{p*100:.12g}%"
        title += msg("（按未舍入值判定）", " (unrounded for thresholds)")
    hint = msg("请填写个体参数或载入示例", "Enter the inputs or load the example") if empty else html(model)
    state = ""
    body = ""
    if cuts:
        low, high, c = (cuts[k] for k in ("low", "high", "threshold"))
        names = msg(["低风险","中风险","高风险"], ["Low risk","Moderate risk","High risk"])
        colors = ["#128780", "#cb902f", "#ab3862"]
        active = -1 if empty else int(p >= low) + int(p >= high)
        if not empty:
            state = f'<span class="badge">{names[active]}</span>'
        l, h = f'{low:.8%}'.rstrip('%').rstrip('0').rstrip('.')+'%', f'{high:.8%}'.rstrip('%').rstrip('0').rstrip('.')+'%'
        scale = f'linear-gradient(to right,{colors[0]} 0 {low:.8%},{colors[1]} {low:.8%} {high:.8%},{colors[2]} {high:.8%} 100%)'
        dot = '' if empty else f'<i class="dot" style="left:{p:.8%}"></i>'
        body = f'<div class="lead">{msg("风险分层","Risk strata")}</div><div class="ruler" style="background:{scale}">{dot}</div>'
        for i, region in enumerate([f'&lt; {l}',f'{l} – &lt; {h}',f'≥ {h}']):
            bg = 'background:#edf4f9;font-weight:600' if i == active else ''
            body += f'<div class="band" style="{bg}"><i style="background:{colors[i]}"></i>{names[i]}<b>{region}</b></div>'
        relation = '' if empty else msg('已达到' if p >= c else '未达到', 'Met' if p >= c else 'Below')
        body += f'<div class="rule between mini"><span>{msg("分类阈值","Classification threshold")}　{c*100:.7g}%</span><b>{relation}</b></div>'
    return f"""<div class="hero"><div class="between"><span>{title}</span>{state}</div>
    <div class="big">{summary}</div><div class="mini">{hint}</div></div>
    <div class="panel">{body}</div>"""


def topline(items):
    return '<div class="topline">'+''.join(f'<span>{k}<strong>{v}</strong></span>' for k,v in items)+'</div>'


def table(head, rows):
    header = ''.join(f'<th>{v}</th>' for v in head)
    lines = ''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)
    return f'<div class="wide"><table><thead><tr>{header}</tr></thead><tbody>{lines}</tbody></table></div>'


def ruler(title, detail, ticks, width, point, score, selected=None):
    # Axis labels and the highlighted score have separate columns. De-duplicate
    # labels in tight ranges while retaining every tick and its accessible title.
    axis = f'<div class="axis" style="width:{width:.6%}"></div>'
    occupied = []
    for u, text in sorted(ticks, key=lambda item: (item[1] != selected, item[0])):
        axis += f'<span class="tick" title="{html(text)}" style="left:{u:.6%}"></span>'
        half = max(.042, sum(.032 if ord(t)>127 else .019 for t in text))
        shift = 0 if u < half else 1 if u > 1-half else .5
        lo = u - 2*half*shift
        hi = lo + 2*half
        if len(text)<=11 and all(lo>b+.019 or hi<a-.019 for a,b in occupied):
            emphasis = "font-weight:bold;color:#086965" if text==selected else ""
            axis += f'<span class="ticklabel" style="left:{u:.6%};transform:translateX(-{100*shift}%);{emphasis}">{html(text)}</span>'
            occupied.append((lo,hi))
    if point is not None:
        axis += f'<span class="dot" style="left:{point:.6%}"></span>'
    return f'<div class="row"><div><b>{title}</b><div class="mini">{detail}</div></div><div class="scale">{axis}</div><div class="score">{score}</div></div>'


def draw_points(points, values, p):
    limit, total = points['limit'], points['total']
    body = topline([(msg("总分","Total points"), f"{total:.1f}"), (msg("事件概率","Probability"), pct(p))])
    body += ruler("Points", "", [(i/5,str(20*i)) for i in range(6)], 1, None, "Score")
    for r in sorted(points["rows"], key=lambda r: -max(r["ticks"])):
        f = r["field"]
        if "levels" in f:
            ticks = [(s/100, v) for s,v in zip(r["ticks"], f["levels"], strict=True)]
        else:
            lo, hi = f['min'], f['max']
            n = max(1, int(max(r['ticks']) / 23))
            a, b = r["ticks"]
            ticks = [((a+(b-a)*i/n)/100, f"{lo+(hi-lo)*i/n:.4g}") for i in range(n+1)]
        body += ruler(html(f['name']), display(f, values[f["name"]]), ticks,
                      max(r["ticks"])/100, r["points"]/100, f'{r["points"]:.1f}', values[f["name"]] if "levels" in f else None)
    body += ruler("Total points", "", [(i/4, f"{limit*i/4:.1f}") for i in range(5)], 1, total/limit, f"{total:.1f}")
    # Map probabilities to the same total-points axis via the logit.
    ticks = []
    for v in (.001,.005,.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,.99,.995,.999):
        u = (math.log(v/(1-v)) - points["offset"]) / (limit * points["unit"])
        if 0 <= u <= 1:
            ticks.append((u, f"{v:.3g}"))
    if len(ticks)<2:
        ticks = [(u, f'{sigmoid(points["offset"] + limit*points["unit"]*u):.4g}') for u in (0,.5,1)]
    body += ruler("Probability", "", ticks, 1, total/limit, pct(p))
    paint(body)
    st.caption(msg("圆点标出当前输入对应的分值。分类刻度过密时仅显示部分标签，明细列出所有水平。",
                   "Dots mark the current input. See details for every category when labels are close together."))
    with st.expander(msg("逐项得分与模型方程", "Point details and model equation")):
        rows = []
        for r in points['rows']:
            f = r["field"]
            levels = f.get('levels')
            if levels:
                for v,t,b in zip(levels, r['ticks'], r['terms'], strict=True):
                    rows.append((html(f['name']), html(v), "✓" if v==str(values[f["name"]]) else "", num(b),f"{t:.3f}"))
            else:
                rows.append((html(f['name']), display(f, values[f["name"]]), "✓", num(r["term"]), f'{r["points"]:.3f}'))
        paint(table(["Variable","Value","Selected","Logit contribution","Points"], rows))
        terms = data["model"]["columns"]
        if "center" in data["model"]:
            terms = [f"(({name} − ({c:.15g})) / {s:.15g})" for name,c,s in
                     zip(terms, data["model"]["center"], data["model"]["scale"], strict=True)]
        st.text(f'logit(p) = {points["intercept"]:.10g}' + ''.join(
            f' {b:+.10g} × {name}' for b,name in zip(points["coefficients"], terms, strict=True)))
        st.text(f'logit(p) = {points["offset"]:.8g} + {points["unit"]:.8g} × Total points = {points["eta"]:.8g}')

def draw_shap(data, values, p):
    base, phi, method = explain(data, values)
    rose, teal = "#a82862", "#0e8689"
    ordered = sorted(zip(data["fields"], phi, strict=True), key=lambda x:-abs(x[1]))
    start = base
    path = []
    for f, contribution in ordered:
        path.append((f, contribution, start, start+contribution))
        start += contribution
    lo = min([base]+[b for _,_,_,b in path])
    hi = max([base]+[b for _,_,_,b in path])
    span = hi-lo or 1
    def pos(v):
        return (v-lo)/span if hi>lo else .5
    def delta(d):
        return f"{d*100:+.2f}" if abs(d) >= .00005 else ("0" if d == 0 else f"{d*100:+.2g}")
    body = topline([(msg("参考概率","Reference"),pct(base)),
                    (msg("变化（百分点）","Change (pp)"), delta(p-base)),
                    (msg("事件概率","Prediction"), pct(p))])
    pos_sum = math.fsum(d for d in phi if d > 0)
    neg_sum = math.fsum(d for d in phi if d < 0)
    total = pos_sum-neg_sum
    if total:
        # Separate pushing and opposing forces. Width encodes total absolute contribution.
        body += f"""<div class="between" style="margin:18px 0 8px;font-size:.88rem">
        <b style="color:{rose}">{msg('推高概率', 'Increase')} {delta(pos_sum)} →</b>
        <b style="color:{teal}">← {msg('降低概率','Decrease')} {delta(neg_sum)}</b></div>
        <div style="display:flex;gap:2px;height:14px;overflow:hidden;border-radius:4px">"""
        for sign, color in ((1,rose),(-1,teal)):
            segments = [(f,d) for f,d in ordered if d*sign>0]
            for f,d in (segments if sign==1 else reversed(segments)):
                body += f'<div title="{html(f["name"])} {delta(d)}" style="background:{color};flex:{abs(d)/total:.12f} 1 0"></div>'
        body += '</div>'
    else:
        body += f'<div class="mini">{msg("各项贡献均为零。可调整输入后重新计算。","All contributions are zero relative to the reference.")}</div>'
    if total:
        body += f'<div class="between rule mini"><span>Variable</span><span>SHAP · {msg("百分点","percentage points")}</span></div>'
    rows = []
    nonzero = [item for item in path if item[1] != 0]
    for j,(f,d,a,b) in enumerate(path):
        value = display(f, values[f["name"]])
        name = html(f['name'])
        rows.append([name, display(f,f['reference']), value, delta(d)])
        if not d:
            continue
        color = rose if d>0 else teal
        left, right = sorted([pos(a),pos(b)])
        arrow = "0 0,calc(100% - min(8px,40%)) 0,100% 50%,calc(100% - min(8px,40%)) 100%,0 100%" if d>=0 else "100% 0,min(8px,40%) 0,0 50%,min(8px,40%) 100%,100% 100%"
        link = f'<i class="join" style="left:{pos(b):.6%}"></i>' if j+1<len(nonzero) else ''
        body += f"""<div class="row"><div><b>{name}</b><div class="mini">{value}</div></div>
        <div class="bar"><i class="ref" style="left:{pos(base):.6%}"></i>{link}
        <span style="left:{left:.6%};width:{right-left:.6%};background:{color};clip-path:polygon({arrow})"></span></div>
        <div class="score" style="color:{color}">{delta(d)}</div></div>"""
    if len(path)>len(nonzero):
        body += f'<div class="mini" style="padding:8px 0">{msg("贡献为零的变量见下方明细。","Zero contributions are listed in the details.")}</div>'
    if total:
        body += f'<div class="between mini" style="margin-top:12px"><span>{msg("虚线为参考概率","Dashed line marks reference")} · {pct(base)}</span><b>{msg("最终概率","Prediction")} · {pct(p)}</b></div>'
    paint(body)
    how = msg("精确枚举","Exact enumeration") if method=="exact" else msg("16 对正反排列估计","Estimate using 16 paired permutations")
    st.caption(how + msg("。以训练中位数和众数组成的示例为参考，按变量整组替换。贡献表示概率变化，不代表因果效应。",
                           ". The reference combines training medians and modes. Grouped effects are probability changes, not causal effects."))
    with st.expander(msg("对照参考值与当前输入","Compare inputs with the reference")):
        paint(table(["Variable","Reference","Input","SHAP (pp)"],rows))


file = Path(__file__).with_name("model.json")
info = file.stat()
stamp = (str(file), info.st_mtime_ns, info.st_size, info.st_ino)
if st.session_state.get("package_stamp") != stamp:
    for k in list(st.session_state):
        if k.startswith("v_") or k in {"submitted", "view", "selected"}:
            del st.session_state[k]
    st.session_state.package_stamp = stamp
root = read_model(stamp)
models = [root, *root.get("alternatives", [])]
fields = root["fields"]
head, language = st.columns([5,1.5],vertical_alignment="center")
with language:
    en = st.selectbox("Language / 语言", ["中文","English"], key="language", label_visibility="collapsed") == "English"
with head:
    endpoint = html(root["outcome"]) + " = " + html(root["event"])
    paint(f"""<div class="brand"><div class="logo">
<span aria-hidden="true"></span></div><div><div class="title">{msg('个体风险计算器','Individual risk calculator')}</div>
    <div class="mini">{msg('预测事件','Event')}　{endpoint}</div></div></div>""")
if len(models)>1:
    names = [m["label"].split(" · ")[0] for m in models]
    choices = [names[0] + msg("（最终模型）"," (final model)")] + names[1:]
    widget = st.segmented_control if len(models)<=4 else st.selectbox
    kwargs = dict(default=0, required=True) if len(models)<=4 else {}
    which = widget(msg("预测模型","Prediction model"), list(range(len(models))), format_func=choices.__getitem__,
                   key="selected", **kwargs)
else:
    which = 0
data = dict(root, **models[which])
model = data["model"]
shown = data["label"].split(" · ")[0]
if len(models)==1:
    paint(f'<div class="badge">{html(shown)}</div>')
if "bases" in model:
    st.caption(msg("融合成员　", "Members　") + data["label"].partition(" · ")[2])
if which:
    st.caption(msg("当前为对照模型。正式报告和离线计算器使用最终模型。","Comparison only. The report and offline calculator use the final model."))


def example_value(f, index):
    # Keep the one-click demonstration distinct from the SHAP baseline.
    if "levels" in f:
        return next(v for v in f["levels"] if v != f["reference"])
    ref = f["reference"]
    edge = f["min"] if index % 2 else f["max"]
    if edge == ref:
        edge = f["max"] if index % 2 else f["min"]
    value = ref + .4*(edge-ref)
    rounded = round(value) if all(float(f[k]).is_integer() for k in ("min", "max")) else float(f"{value:.5g}")
    return float(rounded if f["min"]<=rounded<=f["max"] and rounded!=ref else edge)


def reset(example=False):
    st.session_state.pop("submitted", None)
    for i,f in enumerate(fields):
        st.session_state[f"v_{i}"] = example_value(f, i) if example else None


def clear_result():
    st.session_state.pop("submitted", None)


left, right = st.columns([1.55,1], gap="medium")
values = {}
with left, st.container(key="controls"):
    paint(f'<div class="between"><span class="lead">{msg("个体参数","Individual inputs")}</span><span class="mini">{len(fields)} {msg("项指标","predictors")}</span></div>')
    for i,f in enumerate(fields):
        if not i%2:
            cols = st.columns(2)
        name, key = f["name"], f"v_{i}"
        with cols[i%2]:
            if "levels" in f:
                values[name] = st.selectbox(label(name), f["levels"], index=None, key=key, on_change=clear_result,
                                             placeholder=msg("请选择","Select a value"))
            else:
                unit = (" ("+f["unit"]+")") if f.get("unit") else ""
                hint = msg("训练范围 ","Training range ")+num(f["min"])+" – "+num(f["max"])
                values[name] = st.number_input(label(name+unit), value=None, step=None, format="%.12g",
                                               key=key, placeholder=hint, on_change=clear_result)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        run = st.button(msg("计算风险","Calculate risk"),type="primary",icon=":material/calculate:",width="stretch")
        st.button(msg("载入示例","Load example"), on_click=reset,args=(True,))
        st.button(msg("清空","Reset"), on_click=reset,type="tertiary")
    st.caption(msg("请按训练时的单位输入。可先载入一组合成数值试算。",
                   "Use the training units. Load a synthetic example to try the model."))
    if run:
        missing = [k for k,v in values.items() if v is None]
        if missing:
            clear_result()
            st.error(msg("请补全以下变量。","Complete these fields."))
            st.text(" · ".join(missing))
        else:
            st.session_state.submitted = values.copy()

p, outside = None, []
if st.session_state.get("submitted") == values:
    try:
        p, outside = predict(data, values)
    except (ValueError, ArithmeticError):
        st.error(msg("无法计算，请核对输入值和单位。","Check the values and their units."))
with right:
    with st.container(key="report"):
        paint(panel(p, shown, data.get("cuts")))
    if outside:
        st.warning(msg("输入超出训练范围，请核对单位。结果属于外推，需谨慎解读。",
                       "Out of training range. Check units. This estimate is an extrapolation."))
        st.text(", ".join(outside))


if p is not None:
    with st.container(key="detail"):
        points = None
        if model["kind"] in REGRESSION and not outside:
            try:
                points = nomogram(data, values)
            except (ValueError, ArithmeticError):
                st.warning(msg("分值换算未通过数值核对，已隐藏列线图。","Point verification failed. Nomogram hidden."))
        tab = "shap"
        if points:
            tab = st.segmented_control(msg("个体解释","Individual explanation"), ["points","shap"],
                        format_func={"points":msg("动态列线图","Nomogram"),"shap":msg("SHAP 贡献","SHAP contributions")}.__getitem__,
                        default="points",required=True,key="view",label_visibility="collapsed")
        else:
            paint(f'<div class="lead">{msg("SHAP 个体解释","Individual SHAP contributions")}</div>')
        if tab=="points":
            draw_points(points, values, p)
        else:
            with st.spinner(msg("正在计算各变量的贡献…","Calculating contributions…")):
                try:
                    draw_shap(data, values, p)
                except (ValueError, ArithmeticError):
                    st.warning(msg("无法核对本次贡献，已隐藏解释图。请核对输入范围。",
                                   "The contributions could not be verified. Check the input ranges."))
st.caption(msg("仅供研究演示，不用于诊疗。请按建模时的单位输入，不要填写个人身份信息。输入由本应用所在服务器处理。",
               "Research use only. Use the original units. This server processes your inputs. Do not enter identifying information."))
