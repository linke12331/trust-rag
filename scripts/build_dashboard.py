"""生成离线交互看板 dashboard/index.html（单文件，无 CDN / 无外部依赖）。

展示内容：
  · 关键指标卡片（覆盖率、误答率、ECE、AURC）
  · 图 1–5（相对路径引用 figures/）
  · 246 条逐题案例表（可按键筛选决策码、搜索 sample_id）
  · 决策码分布
"""
from __future__ import annotations

import base64
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "experiments", "out")
DASH = os.path.join(ROOT, "dashboard")

HEAD = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>trust-rag · 证据路径 / 校准 / 弃权 看板</title>
<style>
 :root{--bg:#0f1720;--card:#18232e;--fg:#e8eef5;--muted:#8fa3b8;--accent:#4da3ff;--warn:#ff8f5a;}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 "Microsoft YaHei",system-ui,sans-serif}
 header{padding:22px 28px;border-bottom:1px solid #24313f}
 h1{margin:0 0 6px;font-size:20px}
 h2{font-size:16px;margin:26px 0 10px}
 .sub{color:var(--muted);font-size:13px}
 .wrap{padding:18px 28px 60px;max-width:1180px;margin:0 auto}
 .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
 .card{background:var(--card);border:1px solid #24313f;border-radius:10px;padding:14px 16px}
 .card .k{color:var(--muted);font-size:12px}
 .card .v{font-size:22px;font-weight:700;margin-top:4px}
 .card .d{color:var(--muted);font-size:12px;margin-top:2px}
 .good{color:#5fd08a}.bad{color:var(--warn)}
 figure{margin:14px 0;background:#fff;border-radius:10px;padding:10px}
 figure img{width:100%;height:auto;display:block}
 figcaption{color:var(--muted);font-size:12px;padding:6px 4px 0;background:var(--bg)}
 table{border-collapse:collapse;width:100%;font-size:12.5px}
 th,td{border-bottom:1px solid #24313f;padding:6px 8px;text-align:left;white-space:nowrap}
 th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--bg)}
 tr:hover td{background:#1d2b38}
 .toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
 button{background:#22303d;color:var(--fg);border:1px solid #2f4252;border-radius:6px;padding:5px 10px;cursor:pointer;font-size:12.5px}
 button.on{background:var(--accent);color:#0a1723;border-color:var(--accent);font-weight:700}
 input{background:#22303d;color:var(--fg);border:1px solid #2f4252;border-radius:6px;padding:5px 8px;font-size:12.5px}
 .scroll{max-height:520px;overflow:auto;border:1px solid #24313f;border-radius:10px}
 code{color:#9ecbff}
 .two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
 body.compact .cards, body.compact .two, body.compact figure {display:none}
 body.compact .scroll{max-height:none}
 @media(max-width:900px){.two{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <h1>trust-rag · 低资源语言检索增强推理的可信性看板</h1>
  <div class="sub">客家话 hak_Hani · 246 题测试集 · 30% 噪声知识库 · 5 折交叉拟合（out-of-fold）· 数据由 scripts/run_all.py 现算</div>
</header>
<div class="wrap">
"""

TAIL = """
<div class="sub" style="margin-top:28px">复现：<code>python scripts/run_all.py &amp;&amp; python scripts/make_figures.py &amp;&amp; python scripts/build_dashboard.py</code></div>
</div>
<script>
const DATA = __DATA__;
const buttonBar = document.getElementById('codebar');
const codes = Object.keys(DATA.codes);
const params = new URLSearchParams(location.search);
const state = {code: params.get('code') || 'ALL', q: params.get('q') || ''};
function render(){
  const rows = DATA.rows.filter(r =>
      (state.code === 'ALL' || r.code === state.code) &&
      (state.q === '' || r.sample_id.includes(state.q)));
  document.getElementById('cnt').textContent = rows.length;
  const tb = document.getElementById('tbody');
  tb.innerHTML = rows.map(r => `<tr>
      <td>${r.sample_id}</td><td>${r.code}</td>
      <td>${r.y}</td><td>${r.v_overall.toFixed(3)}</td>
      <td>${r.support_min.toFixed(3)}</td><td>${r.p_len}</td>
      <td>${r.calibrated_prob.toFixed(3)}</td><td>${r.ans_len}</td></tr>`).join('');
}
codes.concat(['ALL']).forEach(c => {
  const b = document.createElement('button');
  b.textContent = c === 'ALL' ? '全部' : c;
  b.onclick = () => { state.code = c;
      [...buttonBar.querySelectorAll('button')].forEach(x => x.classList.remove('on'));
      b.classList.add('on'); render(); };
  if (c === state.code) b.classList.add('on');
  buttonBar.appendChild(b);
});
document.getElementById('q').value = state.q;
if (params.get('view') === 'table') {
  document.body.classList.add('compact');
}
document.getElementById('q').addEventListener('input', e => { state.q = e.target.value.trim(); render(); });
render();
</script>
</body></html>
"""


def main() -> None:
    os.makedirs(DASH, exist_ok=True)
    e1 = json.load(open(os.path.join(OUTDIR, "exp1_path_search.json"), encoding="utf-8"))
    e2 = json.load(open(os.path.join(OUTDIR, "exp2_calibration.json"), encoding="utf-8"))
    e3 = json.load(open(os.path.join(OUTDIR, "exp3_decision.json"), encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(OUTDIR, "samples_full.csv"), encoding="utf-8")))

    m = e2["metrics"]
    p0, p2 = e3["P0_no_abstention"], e3["P2_five_level_decision"]
    cards = [
        ("覆盖率（作答比例）", f"{p2['coverage']:.3f}", f"系统原样 {p0['coverage']:.3f}"),
        ("作答时误答率", f"{p2['wrong_rate_when_answering']:.3f}", f"系统原样 {p0['wrong_rate_when_answering']:.3f}"),
        ("校准 ECE", f"{m['M1_calib_nli_primary']['ece']:.3f}", f"现状 {m['B0_v_overall']['ece']:.3f}"),
        ("校准 AUROC", f"{m['M1_calib_nli_primary']['auroc']:.3f}", f"现状 {m['B0_v_overall']['auroc']:.3f}"),
        ("风险-覆盖 AURC", f"{e3['aurc']['fused']:.3f}", f"NLI {e3['aurc']['nli_verifier']:.3f}"),
        ("证据支撑度 AUROC", f"{[r['auroc'] for r in e1['auroc_table'] if r['key']=='support_min'][0]:.3f}", "NLI v_overall 0.577"),
    ]
    html = [HEAD]
    html.append('<div class="cards">')
    for k, v, d in cards:
        html.append(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div>'
                    f'<div class="d">{d}</div></div>')
    html.append("</div>")

    figs = [
        ("fig1_signal_auroc.png", "图 1  证据信号判别力（AUROC）"),
        ("fig5_support_hist.png", "图 2  最小证据支撑度分布（答对 / 答错）"),
        ("fig2_reliability.png", "图 3  可靠性曲线"),
        ("fig3_risk_coverage.png", "图 4  风险-覆盖曲线（自动弃权）"),
        ("fig4_policies.png", "图 5  三种弃权策略的覆盖率 / 误答率权衡"),
    ]
    html.append('<div class="two">')
    for name, cap in figs:
        b64 = base64.b64encode(open(os.path.join(ROOT, "figures", name), "rb").read()).decode()
        html.append(f'<figure><img src="data:image/png;base64,{b64}" alt="{name}">'
                    f'<figcaption>{cap}</figcaption></figure>')
    html.append("</div>")

    html.append(f'<h2>决策码分布（共 {len(rows)} 题）</h2><div class="cards">')
    for code, n in sorted(e3["code_distribution"].items(), key=lambda x: -x[1]):
        html.append(f'<div class="card"><div class="k">{code}</div><div class="v">{n}</div>'
                    f'<div class="d">{n/len(rows)*100:.1f}%</div></div>')
    html.append("</div>")

    html.append('<h2 id="cases">逐题案例（可筛选；也支持 URL 参数 ?code=码&amp;q=关键词 预置状态）</h2>')
    html.append('<div class="toolbar"><span id="codebar"></span>'
                '<input id="q" placeholder="搜索 sample_id，如 0014" />'
                '&nbsp;<span class="sub">命中 <b id="cnt">0</b> 条</span></div>')
    html.append('<div class="scroll"><table><thead><tr>'
                '<th>sample_id</th><th>决策码</th><th>是否答对</th><th>NLI v_overall</th>'
                '<th>support_min</th><th>支撑跳数</th><th>校准概率</th><th>答案长度</th>'
                '</tr></thead><tbody id="tbody"></tbody></table></div>')

    data = {
        "codes": e3["code_distribution"],
        "rows": [
            {
                "sample_id": r["sample_id"], "code": r["decision_code"], "y": int(r["y"]),
                "v_overall": float(r["v_overall"]), "support_min": float(r["support_min"]),
                "p_len": int(round(float(r["mean_hops_astar"]))),
                "calibrated_prob": float(r["calibrated_prob"]), "ans_len": int(r["ans_len"]),
            }
            for r in rows
        ],
    }
    html.append(TAIL.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    out = os.path.join(DASH, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    print("written:", out)


if __name__ == "__main__":
    main()
