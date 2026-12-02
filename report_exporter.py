"""Export Four-Quadrant evaluation outputs to Excel and offline interactive HTML."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from store_quadrant_model import ModelOutput


QUADRANT_SUMMARY_ORDER = [
    "Q1_明星标杆店",
    "Q1_相对领先(未达底线)",
    "Q4_流量漏斗店",
    "Q2_逆势精耕店",
    "Q3_双弱预警店",
]


def export_excel_report(output: ModelOutput, excel_path: Path) -> None:
    """Write multi-sheet formatted Excel workbook for operations and management review."""
    excel_path.parent.mkdir(parents=True, exist_ok=True)

    res = output.results
    latest_period = str(res["period"].max())
    latest_df = res[res["period"] == latest_period].copy()

    summary_rows = []
    total_n = len(latest_df)
    for label in QUADRANT_SUMMARY_ORDER:
        if label == "Q1_明星标杆店":
            sub = latest_df[(latest_df["quadrant_code"] == "Q1") & latest_df["star_qualified"]]
        elif label == "Q1_相对领先(未达底线)":
            sub = latest_df[(latest_df["quadrant_code"] == "Q1") & ~latest_df["star_qualified"]]
        else:
            sub = latest_df[latest_df["level1_quadrant_tag"] == label]
        if sub.empty:
            continue
        summary_rows.append(
            {
                "主象限标签": label,
                "门店数": len(sub),
                "占比": round(len(sub) / total_n, 4) if total_n else 0.0,
                "X_场域势能中位数": round(float(sub["x_score"].median()), 1),
                "Y_经营效能中位数": round(float(sub["y_score"].median()), 1),
                "进店率中位数": round(float(sub["raw_attraction_rate"].median()), 4),
                "转化率中位数": round(float(sub["conversion_rate"].median()), 4),
                "客单价中位数": round(float(sub["atv"].median()), 1),
                "老客占比中位数": round(float(sub["old_customer_ratio"].median()), 4),
                "销售达成率中位数": round(float(sub["sales_achievement_rate"].median()), 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        latest_df.to_excel(writer, sheet_name="最新期打标结果", index=False)
        summary_df.to_excel(writer, sheet_name="四象限汇总统计", index=False)
        res.to_excel(writer, sheet_name="全周期历史明细", index=False)
        output.weights_summary.to_excel(writer, sheet_name="模型权重配置", index=False)
        output.audit_log.to_excel(writer, sheet_name="数据与竞品审计日志", index=False)

        header_fill = PatternFill(start_color="1B2A4A", end_color="1B2A4A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=10)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col[:80])
                ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 4, 12), 42)


def export_html_dashboard(output: ModelOutput, html_path: Path) -> None:
    """Generate a self-contained offline interactive four-quadrant scatter dashboard."""
    html_path.parent.mkdir(parents=True, exist_ok=True)

    res = output.results
    latest_period = str(res["period"].max())
    latest = res[res["period"] == latest_period].copy()

    records = []
    for r in latest.itertuples():
        records.append(
            {
                "store_id": r.store_id,
                "store_name": r.store_name,
                "peer_group": r.peer_group,
                "age": int(r.store_age_months),
                "x": round(float(r.x_score), 1),
                "y": round(float(r.y_score), 1),
                "q_code": r.quadrant_code,
                "q_label": r.level1_quadrant_tag,
                "star_qualified": bool(r.star_qualified),
                "distance": round(float(r.quadrant_intensity), 1),
                "intensity_band": r.quadrant_intensity_band,
                "bottlenecks": r.level2_bottleneck_tags,
                "strengths": r.level2_strength_tags,
                "comp_tag": r.level3_competitor_tag,
                "migration": r.level3_migration_tag,
                "hw_flag": r.hardware_flag,
                "mall": round(float(r.mall_traffic), 0),
                "floor": round(float(r.floor_traffic), 0),
                "passing": round(float(r.passing_traffic), 0),
                "entry": round(float(r.entry_traffic), 0),
                "ar": round(float(r.raw_attraction_rate) * 100, 1),
                "cr": round(float(r.conversion_rate) * 100, 1),
                "sar": round(float(r.sales_achievement_rate) * 100, 1),
                "atv": round(float(r.atv), 0),
                "old_ratio": round(float(r.old_customer_ratio) * 100, 1),
                "target_old": round(float(r.target_old_ratio) * 100, 1),
                "peak3": round(float(r.peak3_share) * 100, 1),
                "peak_hour": int(r.peak_hour),
            }
        )

    peer_groups = sorted(latest["peer_group"].unique().tolist())
    data_json = json.dumps(records, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    groups_json = json.dumps(peer_groups, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    safe_latest_period = escape(latest_period)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>高端美妆门店四象限评估看板 ({safe_latest_period})</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #131c31;
    --border: #24324d;
    --text: #e6edf7;
    --muted: #93a4c3;
    --q1: #22c55e;
    --q4: #f59e0b;
    --q2: #38bdf8;
    --q3: #ef4444;
    --gold: #d4af37;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px 24px;
  }}
  header {{
    display: flex; justify-content: space-between; align-items: flex-end;
    border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px;
  }}
  h1 {{ margin: 0; font-size: 20px; letter-spacing: 0.5px; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .controls {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  select, input {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 10px; font-size: 13px;
  }}
  .kpi-strip {{
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; border-left: 4px solid var(--gold);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .main-grid {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 15px; color: #f8fafc; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .tooltip {{
    position: fixed; pointer-events: none; background: rgba(11, 17, 32, 0.96);
    border: 1px solid var(--gold); border-radius: 8px; padding: 10px 12px;
    font-size: 12px; line-height: 1.55; max-width: 320px; display: none; z-index: 99;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .detail-box {{ font-size: 13px; line-height: 1.7; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
    margin: 2px 4px 2px 0; font-weight: 600;
  }}
  .pill-warn {{ background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
  .pill-ok {{ background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }}
  .pill-info {{ background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }}
  .metric-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px;
  }}
  .metric-cell {{
    background: #0d1526; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
  }}
  .metric-cell .m-name {{ font-size: 11px; color: var(--muted); }}
  .metric-cell .m-val {{ font-size: 15px; font-weight: 700; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 12px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #0f172a; position: sticky; top: 0; }}
  tr:hover {{ background: rgba(212, 175, 55, 0.08); cursor: pointer; }}
  .table-wrap {{ max-height: 320px; overflow-y: auto; margin-top: 18px; }}
  .chart-note {{ color: var(--muted); font-size: 12px; margin: -6px 0 10px; line-height: 1.5; }}
  @media (max-width: 1100px) {{ .kpi-strip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 700px) {{ body {{ padding: 14px; }} header {{ align-items: flex-start; flex-direction: column; gap: 12px; }} .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .main-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <div>
    <h1>高端美妆门店 Performance 四象限精准定位看板</h1>
    <div class="subtitle">评估周期：{safe_latest_period} ｜ X轴：外部场域流量势能 (TPI) ｜ Y轴：门店经营效能 (OEI)</div>
  </div>
  <div class="controls">
    <select id="groupFilter"><option value="ALL">全部同组分层</option></select>
    <select id="quadFilter">
      <option value="ALL">全部象限</option>
      <option value="Q1">Q1 几何象限：高流量 × 高效能</option>
      <option value="Q4">Q4 流量漏斗店</option>
      <option value="Q2">Q2 逆势精耕店</option>
      <option value="Q3">Q3 双弱预警店</option>
    </select>
    <input id="searchInput" type="text" placeholder="搜索门店名/编码..." />
  </div>
</header>

<div class="kpi-strip" id="kpiStrip"></div>

<div class="main-grid">
  <div class="card">
    <h2>经典四象限门店分布（点击圆点查看单店漏斗诊断）</h2>
    <div class="chart-note">颜色与筛选按几何象限编码；Q1 区域同时包含达标明星标杆店和未达明星门槛的相对领先店。</div>
    <svg id="quadSvg" viewBox="0 0 680 500"></svg>
  </div>
  <div class="card">
    <h2>单店三层打标与漏斗透视</h2>
    <div id="detailPanel" class="detail-box" style="color: var(--muted);">
      将鼠标悬停在左侧散点图上预览，或点击任意门店查看完整漏斗与竞品校验详情。
    </div>
  </div>
</div>

<div class="card table-wrap">
  <h2>门店打标明细列表</h2>
  <table>
    <thead>
      <tr>
        <th>门店</th><th>分组</th><th>X场域</th><th>Y效能</th><th>Level 1 主标签</th>
        <th>Level 2 病灶归因</th><th>Level 3 竞品校验</th><th>迁移趋势</th>
      </tr>
    </thead>
    <tbody id="storeTableBody"></tbody>
  </table>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = {data_json};
const GROUPS = {groups_json};
const COLORS = {{ Q1: "#22c55e", Q4: "#f59e0b", Q2: "#38bdf8", Q3: "#ef4444" }};

function escapeHTML(value) {{
  return String(value ?? "").replace(/[&<>"']/g, ch => {{
    if (ch === "&") return "&amp;";
    if (ch === "<") return "&lt;";
    if (ch === ">") return "&gt;";
    if (ch === '"') return "&quot;";
    return "&#39;";
  }});
}}

const groupSel = document.getElementById("groupFilter");
GROUPS.forEach(g => {{
  const opt = document.createElement("option");
  opt.value = g; opt.textContent = g; groupSel.appendChild(opt);
}});

function getFiltered() {{
  const g = groupSel.value;
  const q = document.getElementById("quadFilter").value;
  const kw = document.getElementById("searchInput").value.trim().toLowerCase();
  return DATA.filter(d =>
    (g === "ALL" || d.peer_group === g) &&
    (q === "ALL" || d.q_code === q) &&
    (!kw || d.store_name.toLowerCase().includes(kw) || d.store_id.toLowerCase().includes(kw))
  );
}}

function renderKPIs(rows) {{
  const defs = [
    ["Q1_STAR", "Q1 达标明星标杆", COLORS.Q1, "高流量 × 高效能且达到销售底线"],
    ["Q1_RELATIVE", "Q1 相对领先", "#86efac", "几何位置达 Q1，未达到明星底线"],
    ["Q4", "Q4 流量漏斗店 (首要整改)", COLORS.Q4, "高流量 × 低效能"],
    ["Q2", "Q2 逆势精耕店 (潜力黑马)", COLORS.Q2, "低流量 × 高效能"],
    ["Q3", "Q3 双弱预警店 (重构/止损)", COLORS.Q3, "低流量 × 低效能"],
  ];
  const n = rows.length;
  document.getElementById("kpiStrip").innerHTML = defs.map(([code, title, col, desc]) => {{
    const cnt = rows.filter(r => code === "Q1_STAR" ? r.q_code === "Q1" && r.star_qualified :
      code === "Q1_RELATIVE" ? r.q_code === "Q1" && !r.star_qualified : r.q_code === code).length;
    return `<div class="kpi" style="border-left-color:${{col}}">
      <div class="label">${{title}}</div>
      <div class="val" style="color:${{col}}">${{cnt}} 家 <span style="font-size:13px;color:var(--muted)">(${{(n ? cnt*100/n : 0).toFixed(0)}}%)</span></div>
      <div class="sub">${{desc}}</div>
    </div>`;
  }}).join("");
}}

function showDetail(d) {{
  const col = COLORS[d.q_code] || "#d4af37";
  const bPills = d.bottlenecks.split(" | ").map(t =>
    `<span class="pill ${{t === '无显著漏斗断层' ? 'pill-ok' : 'pill-warn'}}">${{escapeHTML(t)}}</span>`
  ).join("");
  const sPills = d.strengths === "-" ? "" : d.strengths.split(" | ").map(t =>
    `<span class="pill pill-ok">${{escapeHTML(t)}}</span>`
  ).join("");
  const starStatus = d.star_qualified ? "达标明星标杆" : (d.q_code === "Q1" ? "未达明星门槛，Q1 相对领先" : "不适用");
  document.getElementById("detailPanel").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong style="font-size:16px;color:#fff">${{escapeHTML(d.store_name)}} (${{escapeHTML(d.store_id)}})</strong>
      <span class="pill" style="background:${{col}}26;color:${{col}};border:1px solid ${{col}}">${{escapeHTML(d.q_label)}}</span>
    </div>
    <div style="color:var(--muted);font-size:12px;margin:4px 0 10px 0;">
      分组：${{escapeHTML(d.peer_group)}} ｜ 店龄：${{d.age}}月 ｜ 明星门槛：${{starStatus}}<br/>
      象限强度：${{escapeHTML(d.intensity_band)}} ｜ 距中心(50,50)：${{d.distance}} 分 ｜ 硬件：${{escapeHTML(d.hw_flag)}}
    </div>
    <div><strong>Level 2 病灶诊断：</strong><br/>${{bPills}}</div>
    ${{sPills ? `<div style="margin-top:6px;"><strong>优势亮点：</strong><br/>${{sPills}}</div>` : ""}}
    <div style="margin-top:6px;">
      <strong>Level 3 校验与趋势：</strong>
      <span class="pill pill-info">${{escapeHTML(d.comp_tag)}}</span>
      <span class="pill pill-info">${{escapeHTML(d.migration)}}</span>
    </div>
    <div class="metric-grid">
      <div class="metric-cell"><div class="m-name">X 场域势能分</div><div class="m-val">${{d.x}}</div></div>
      <div class="metric-cell"><div class="m-name">Y 经营效能分</div><div class="m-val">${{d.y}}</div></div>
      <div class="metric-cell"><div class="m-name">销售达成率</div><div class="m-val">${{d.sar}}%</div></div>
      <div class="metric-cell"><div class="m-name">进店率 (进/过)</div><div class="m-val">${{d.ar}}%</div></div>
      <div class="metric-cell"><div class="m-name">成交转化率</div><div class="m-val">${{d.cr}}%</div></div>
      <div class="metric-cell"><div class="m-name">客单价 (ATV)</div><div class="m-val">¥${{d.atv}}</div></div>
      <div class="metric-cell"><div class="m-name">老客占比 (目标)</div><div class="m-val">${{d.old_ratio}}% (${{d.target_old}}%)</div></div>
      <div class="metric-cell"><div class="m-name">Top3高峰占比</div><div class="m-val">${{d.peak3}}% (${{d.peak_hour}}点峰)</div></div>
      <div class="metric-cell"><div class="m-name">过店 / 进店</div><div class="m-val">${{d.passing}} / ${{d.entry}}</div></div>
    </div>
  `;
}}

function renderChart(rows) {{
  const svg = document.getElementById("quadSvg");
  const W = 680, H = 500, pad = {{ l: 56, r: 24, t: 24, b: 48 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const sx = v => pad.l + (v / 100) * pw;
  const sy = v => pad.t + ph - (v / 100) * ph;

  let html = "";
  // Quadrant shaded zones
  html += `<rect x="${{sx(50)}}" y="${{sy(100)}}" width="${{sx(100)-sx(50)}}" height="${{sy(50)-sy(100)}}" fill="rgba(34,197,94,0.06)"/>`;
  html += `<rect x="${{sx(50)}}" y="${{sy(50)}}" width="${{sx(100)-sx(50)}}" height="${{sy(0)-sy(50)}}" fill="rgba(245,158,11,0.06)"/>`;
  html += `<rect x="${{sx(0)}}" y="${{sy(100)}}" width="${{sx(50)-sx(0)}}" height="${{sy(50)-sy(100)}}" fill="rgba(56,189,248,0.06)"/>`;
  html += `<rect x="${{sx(0)}}" y="${{sy(50)}}" width="${{sx(50)-sx(0)}}" height="${{sy(0)-sy(50)}}" fill="rgba(239,68,68,0.06)"/>`;

  // Hysteresis neutral band [47, 53]
  html += `<rect x="${{sx(47)}}" y="${{sy(100)}}" width="${{sx(53)-sx(47)}}" height="${{ph}}" fill="rgba(255,255,255,0.03)"/>`;
  html += `<rect x="${{sx(0)}}" y="${{sy(53)}}" width="${{pw}}" height="${{sy(47)-sy(53)}}" fill="rgba(255,255,255,0.03)"/>`;

  // Grid & axes
  [0, 25, 50, 75, 100].forEach(t => {{
    const dash = t === 50 ? 'stroke="#d4af37" stroke-width="1.5" stroke-dasharray="5,4"' : 'stroke="#24324d" stroke-width="1"';
    html += `<line x1="${{sx(t)}}" y1="${{pad.t}}" x2="${{sx(t)}}" y2="${{pad.t+ph}}" ${{dash}}/>`;
    html += `<line x1="${{pad.l}}" y1="${{sy(t)}}" x2="${{pad.l+pw}}" y2="${{sy(t)}}" ${{dash}}/>`;
    html += `<text x="${{sx(t)}}" y="${{H-24}}" fill="#93a4c3" font-size="11" text-anchor="middle">${{t}}</text>`;
    html += `<text x="${{pad.l-10}}" y="${{sy(t)+4}}" fill="#93a4c3" font-size="11" text-anchor="end">${{t}}</text>`;
  }});

  // Quadrant captions
  html += `<text x="${{sx(97)}}" y="${{sy(95)}}" fill="#22c55e" font-size="12" font-weight="700" text-anchor="end">Q1 高流量 × 高效能</text>`;
  html += `<text x="${{sx(97)}}" y="${{sy(4)}}" fill="#f59e0b" font-size="12" font-weight="700" text-anchor="end">Q4 流量漏斗店 (提效金矿)</text>`;
  html += `<text x="${{sx(3)}}" y="${{sy(95)}}" fill="#38bdf8" font-size="12" font-weight="700" text-anchor="start">Q2 逆势精耕店</text>`;
  html += `<text x="${{sx(3)}}" y="${{sy(4)}}" fill="#ef4444" font-size="12" font-weight="700" text-anchor="start">Q3 双弱预警店</text>`;
  html += `<text x="${{pad.l+pw/2}}" y="${{H-6}}" fill="#cbd5e1" font-size="12" text-anchor="middle">X轴：外部场域流量势能指数 (TPI)</text>`;
  html += `<text x="16" y="${{pad.t+ph/2}}" fill="#cbd5e1" font-size="12" text-anchor="middle" transform="rotate(-90 16 ${{pad.t+ph/2}})">Y轴：门店经营效能指数 (OEI)</text>`;

  rows.forEach((d, idx) => {{
    const col = COLORS[d.q_code] || "#d4af37";
    const r = d.hw_flag !== "正常" ? 8 : 6.5;
    const stroke = d.hw_flag !== "正常" ? "#fff" : "#0b1120";
    html += `<circle class="pt" data-idx="${{idx}}" cx="${{sx(d.x)}}" cy="${{sy(d.y)}}" r="${{r}}" fill="${{col}}" fill-opacity="0.88" stroke="${{stroke}}" stroke-width="1.6" style="cursor:pointer"/>`;
    if (d.distance >= 19 || rows.length <= 16) {{
      html += `<text x="${{sx(d.x)+8}}" y="${{sy(d.y)+4}}" fill="#cbd5e1" font-size="10">${{escapeHTML(d.store_name)}}</text>`;
    }}
  }});
  svg.innerHTML = html;

  const tip = document.getElementById("tooltip");
  svg.querySelectorAll(".pt").forEach(el => {{
    const d = rows[Number(el.dataset.idx)];
    el.addEventListener("mousemove", e => {{
      tip.style.display = "block";
      tip.style.left = (e.clientX + 14) + "px";
      tip.style.top = (e.clientY + 14) + "px";
      tip.innerHTML = `<strong>${{escapeHTML(d.store_name)}}</strong> (${{escapeHTML(d.peer_group)}})<br/>
        主标签：${{escapeHTML(d.q_label)}}<br/>
        X=${{d.x}} ｜ Y=${{d.y}} ｜ 达成率=${{d.sar}}%<br/>
        进店率=${{d.ar}}% ｜ 转化率=${{d.cr}}% ｜ 客单=¥${{d.atv}}<br/>
        病灶：${{escapeHTML(d.bottlenecks)}}<br/>
        竞品：${{escapeHTML(d.comp_tag)}}`;
    }});
    el.addEventListener("mouseleave", () => tip.style.display = "none");
    el.addEventListener("click", () => showDetail(d));
  }});
}}

function renderTable(rows) {{
  const tbody = document.getElementById("storeTableBody");
  tbody.innerHTML = rows.map((d, idx) => `
    <tr data-idx="${{idx}}">
      <td><strong>${{escapeHTML(d.store_name)}}</strong> <span style="color:var(--muted)">${{escapeHTML(d.store_id)}}</span></td>
      <td>${{escapeHTML(d.peer_group)}}</td>
      <td>${{d.x}}</td>
      <td>${{d.y}}</td>
      <td style="color:${{COLORS[d.q_code] || '#d4af37'}};font-weight:600">${{escapeHTML(d.q_label)}}</td>
      <td>${{escapeHTML(d.bottlenecks)}}</td>
      <td>${{escapeHTML(d.comp_tag)}}</td>
      <td>${{escapeHTML(d.migration)}}</td>
    </tr>
  `).join("");
  tbody.querySelectorAll("tr").forEach(tr => {{
    tr.addEventListener("click", () => showDetail(rows[Number(tr.dataset.idx)]));
  }});
}}

function refresh() {{
  const rows = getFiltered();
  renderKPIs(rows);
  renderChart(rows);
  renderTable(rows);
  if (rows.length > 0) showDetail(rows[0]);
}}

groupSel.addEventListener("change", refresh);
document.getElementById("quadFilter").addEventListener("change", refresh);
document.getElementById("searchInput").addEventListener("input", refresh);
refresh();
</script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8", newline="\n")
