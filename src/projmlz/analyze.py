"""
Méliuz — Analisador de Testes A/B de Cashback
Uso: python analyze.py <caminho_do_csv>
"""

import sys
import re
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. CARREGAMENTO E LIMPEZA
# ─────────────────────────────────────────────

def parse_brl(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace("R$ ", "", regex=False)
        .str.replace("R$", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .apply(lambda x: float(x) if re.match(r"^-?\d+(\.\d+)?$", x) else np.nan)
    )


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = df.columns.str.strip()
    df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
    df["compradores"] = pd.to_numeric(df["compradores"], errors="coerce")
    df["comissão"] = parse_brl(df["comissão"])
    df["cashback"] = parse_brl(df["cashback"])
    df["vendas totais"] = parse_brl(df["vendas totais"])
    df = df.dropna(subset=["Data", "Grupos de usuários"])
    df["Grupos de usuários"] = df["Grupos de usuários"].str.strip()
    return df


# ─────────────────────────────────────────────
# 2. MÉTRICAS POR GRUPO
# ─────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Grupos de usuários").agg(
        dias=("Data", "nunique"),
        compradores_total=("compradores", "sum"),
        compradores_media=("compradores", "mean"),
        vendas_total=("vendas totais", "sum"),
        cashback_total=("cashback", "sum"),
        comissao_total=("comissão", "sum"),
    ).reset_index()
    g["ticket_medio"] = g["vendas_total"] / g["compradores_total"]
    g["cashback_pct_vendas"] = g["cashback_total"] / g["vendas_total"] * 100
    g["comissao_pct_vendas"] = g["comissao_total"] / g["vendas_total"] * 100
    g["margem_liquida"] = g["comissao_total"] - g["cashback_total"]
    g["margem_pct"] = g["margem_liquida"] / g["vendas_total"] * 100
    g["roi_cashback"] = g["vendas_total"] / g["cashback_total"]
    return g


# ─────────────────────────────────────────────
# 3. TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────

def statistical_tests(df: pd.DataFrame, grupos: list) -> dict:
    results = {}
    series = {g: df[df["Grupos de usuários"] == g]["compradores"].dropna().values for g in grupos}
    pairs = [(grupos[i], grupos[j]) for i in range(len(grupos)) for j in range(i + 1, len(grupos))]
    for g1, g2 in pairs:
        a, b = series[g1], series[g2]
        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
        cohen_d = (a.mean() - b.mean()) / np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
        results[f"{g1} vs {g2}"] = {
            "t_stat": round(t_stat, 4),
            "p_value": round(p_val, 4),
            "significativo": p_val < 0.05,
            "cohen_d": round(cohen_d, 4),
        }
    if len(grupos) >= 3:
        f_stat, p_anova = stats.f_oneway(*[series[g] for g in grupos])
        results["ANOVA"] = {
            "f_stat": round(f_stat, 4),
            "p_value": round(p_anova, 4),
            "significativo": p_anova < 0.05,
        }
    return results


# ─────────────────────────────────────────────
# 4. DECISÃO AUTOMÁTICA
# ─────────────────────────────────────────────

def decide(metrics: pd.DataFrame, stat_tests: dict, parceiro: str) -> dict:
    m = metrics.copy().reset_index(drop=True)
    grupos_inviáveis = m[m["margem_pct"] <= 0]["Grupos de usuários"].tolist()
    m_viaveis = m[m["margem_pct"] > 0].reset_index(drop=True)
    if m_viaveis.empty:
        m_viaveis = m.reset_index(drop=True)

    scores = pd.Series(0.0, index=m_viaveis.index)
    for idx in m_viaveis.index:
        scores[idx] = (
            m_viaveis["compradores_media"].rank(ascending=False)[idx] * 2 +
            m_viaveis["margem_pct"].rank(ascending=False)[idx] * 3 +
            m_viaveis["roi_cashback"].rank(ascending=False)[idx] * 2 +
            m_viaveis["ticket_medio"].rank(ascending=False)[idx] * 1
        )

    best_idx = scores.idxmin()
    vencedor = m_viaveis.loc[best_idx, "Grupos de usuários"]
    vr = m_viaveis.loc[best_idx]

    stat_nota = []
    for key, val in stat_tests.items():
        if "ANOVA" in key:
            if val["significativo"]:
                stat_nota.append("ANOVA confirma diferença significativa entre grupos (p < 0.05).")
            else:
                stat_nota.append("ANOVA não detectou diferença significativa (p ≥ 0.05) — escalar com cautela.")
        else:
            g1, g2 = key.split(" vs ")
            if vencedor in key and val["significativo"]:
                outro = g2 if vencedor == g1 else g1
                stat_nota.append(f"Diferença vs {outro} é estatisticamente significativa (p = {val['p_value']}).")

    for g in grupos_inviáveis:
        stat_nota.append(
            f"{g} descartado: cashback = comissão em todos os dias "
            f"(margem zero — o Méliuz não reteria receita nessa configuração)."
        )

    confianca = "Alta" if any("confirma" in s for s in stat_nota) else "Moderada"

    return {
        "vencedor": vencedor,
        "margem_pct": round(vr["margem_pct"], 2),
        "roi_cashback": round(vr["roi_cashback"], 2),
        "compradores_media": round(vr["compradores_media"], 1),
        "cashback_pct": round(vr["cashback_pct_vendas"], 2),
        "stat_notas": stat_nota,
        "confianca": confianca,
        "recomendacao": (
            f"Escalar {vencedor} para 100% do tráfego no {parceiro}. "
            f"Melhor combinação de margem líquida ({vr['margem_pct']:.1f}%), "
            f"ROI de cashback ({vr['roi_cashback']:.1f}x) e volume de compradores."
        ),
    }


# ─────────────────────────────────────────────
# 5. VISUALIZAÇÕES
# ─────────────────────────────────────────────

PALETTE = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#0891b2"]


def _bar(ax, labels, values, colors, fmt_fn):
    """Barra simples com label acima, sem risco de colisão."""
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white", linewidth=1.5)
    ymax = max(values) if max(values) > 0 else 1
    ax.set_ylim(0, ymax * 1.28)          # espaço fixo acima para o label
    ax.yaxis.set_visible(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=9)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.04,
            fmt_fn(val),
            ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="#1e293b",
        )


def make_charts(df: pd.DataFrame, metrics: pd.DataFrame, parceiro: str, out_dir: Path) -> Path:
    grupos = metrics["Grupos de usuários"].tolist()
    colors = PALETTE[: len(grupos)]

    fig = plt.figure(figsize=(15, 12), facecolor="white")
    fig.suptitle(f"Análise A/B — {parceiro}", fontsize=16, fontweight="bold",
                 color="#1e293b", y=0.98)

    # Layout: 1 linha temporal larga + 2 linhas de 3 gráficos
    gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.35,
                          left=0.05, right=0.97, top=0.93, bottom=0.05)

    # ── Série temporal ──────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, :])
    for g, c in zip(grupos, colors):
        sub = df[df["Grupos de usuários"] == g].sort_values("Data")
        ax0.plot(sub["Data"], sub["compradores"], label=g, color=c, linewidth=2)
    ax0.set_title("Compradores por Dia", fontsize=11, fontweight="bold", pad=8)
    ax0.set_ylabel("Compradores", fontsize=9)
    ax0.legend(fontsize=9, framealpha=0.5)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.tick_params(labelsize=8)
    ax0.grid(axis="y", alpha=0.25, linestyle="--")

    # ── 6 gráficos de barras ────────────────────────────────────────
    specs = [
        ("compradores_media", "Compradores Médios / Dia",  lambda v: f"{v:.0f}"),
        ("margem_pct",        "Margem Líquida (%)",        lambda v: f"{v:.1f}%"),
        ("roi_cashback",      "ROI do Cashback",           lambda v: f"{v:.1f}x"),
        ("cashback_pct_vendas","Cashback % das Vendas",    lambda v: f"{v:.1f}%"),
        ("ticket_medio",      "Ticket Médio",              lambda v: f"R${v:,.0f}"),
        ("vendas_total",      "GMV Total",                 lambda v: f"R${v/1000:,.0f}k"),
    ]

    positions = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    for (row, col), (colname, title, fmt_fn) in zip(positions, specs):
        ax = fig.add_subplot(gs[row, col])
        _bar(ax, grupos, metrics[colname].tolist(), colors, fmt_fn)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=6)

    chart_path = out_dir / f"charts_{parceiro.lower().replace(' ', '_')}.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    return chart_path


# ─────────────────────────────────────────────
# 6. RELATÓRIO HTML
# ─────────────────────────────────────────────

HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Relatório A/B — {parceiro}</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 14px;
    color: #1e293b;
    background: #f1f5f9;
    padding: 32px 16px;
  }}
  .page {{ max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}

  /* header */
  .header {{
    background: #1e293b;
    color: white;
    border-radius: 12px;
    padding: 32px 36px;
  }}
  .header h1 {{ font-size: 1.6rem; font-weight: 700; }}
  .header p  {{ margin-top: 6px; opacity: 0.6; font-size: 0.85rem; }}

  /* decisão */
  .decision {{
    background: #166534;
    color: white;
    border-radius: 12px;
    padding: 28px 36px;
  }}
  .decision h2 {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: .1em; opacity: .7; margin-bottom: 6px; }}
  .decision .group {{ font-size: 2rem; font-weight: 800; }}
  .decision .rec  {{ margin-top: 8px; opacity: .9; line-height: 1.6; }}
  .badge-conf {{
    display: inline-block;
    margin-top: 12px;
    background: rgba(255,255,255,.15);
    border-radius: 6px;
    padding: 3px 12px;
    font-size: 0.78rem;
  }}

  /* card genérico */
  .card {{
    background: white;
    border-radius: 12px;
    padding: 28px 32px;
    box-shadow: 0 1px 4px rgba(0,0,0,.07);
  }}
  .card h2 {{
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: #64748b;
    margin-bottom: 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid #e2e8f0;
  }}

  /* KPIs */
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; }}
  .kpi {{
    background: #f8fafc;
    border-radius: 10px;
    padding: 18px 20px;
    border-left: 4px solid #2563eb;
  }}
  .kpi .val  {{ font-size: 1.6rem; font-weight: 800; color: #1e293b; }}
  .kpi .lbl  {{ font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: .06em; margin-top: 4px; }}

  /* tabela */
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  thead th {{
    background: #1e293b; color: white;
    padding: 10px 12px; text-align: left; font-weight: 600; font-size: 0.78rem;
  }}
  tbody td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tbody tr:hover td {{ background: #f8fafc; }}
  .win  {{ background: #f0fdf4 !important; }}
  .drop {{ background: #fef2f2 !important; }}
  .badge {{
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; margin-left: 6px;
  }}
  .badge-g {{ background: #dcfce7; color: #15803d; }}
  .badge-r {{ background: #fee2e2; color: #b91c1c; }}

  /* stats */
  .stat-item {{
    background: #f8fafc;
    border-left: 3px solid #2563eb;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
    font-size: 0.85rem;
    line-height: 1.5;
  }}
  .stat-item:last-child {{ margin-bottom: 0; }}
  .stat-item strong {{ display: block; font-size: 0.72rem; text-transform: uppercase; color: #64748b; margin-bottom: 4px; }}
  .ok  {{ color: #16a34a; font-weight: 700; }}
  .nok {{ color: #dc2626; font-weight: 700; }}

  /* alertas */
  .alert {{
    border-radius: 8px; padding: 12px 14px;
    font-size: 0.83rem; line-height: 1.5; margin-top: 10px;
  }}
  .alert-warn   {{ background: #fefce8; border-left: 3px solid #ca8a04; color: #713f12; }}
  .alert-danger {{ background: #fef2f2; border-left: 3px solid #dc2626; color: #7f1d1d; }}

  /* chart */
  .chart img {{ width: 100%; border-radius: 8px; display: block; }}

  /* footer */
  footer {{ text-align: center; font-size: 0.78rem; color: #94a3b8; padding: 8px 0 4px; }}
</style>
</head>
<body>
<div class="page">

  <div class="header">
    <h1>Relatório de Teste A/B — {parceiro}</h1>
    <p>Período: {periodo} &nbsp;&middot;&nbsp; Grupos: {n_grupos} &nbsp;&middot;&nbsp; Gerado em: {data_geracao}</p>
  </div>

  <div class="decision">
    <h2>Decisão recomendada</h2>
    <div class="group">{vencedor}</div>
    <p class="rec">{recomendacao}</p>
    <span class="badge-conf">Confiança estatística: {confianca}</span>
    {alertas_stat}
  </div>

  <div class="card">
    <h2>Indicadores do grupo vencedor</h2>
    <div class="kpis">
      <div class="kpi"><div class="val">{compradores_media}</div><div class="lbl">Compradores / dia</div></div>
      <div class="kpi"><div class="val">{margem_pct}%</div><div class="lbl">Margem líquida</div></div>
      <div class="kpi"><div class="val">{roi_cashback}x</div><div class="lbl">ROI do cashback</div></div>
      <div class="kpi"><div class="val">{cashback_pct}%</div><div class="lbl">Cashback / vendas</div></div>
    </div>
  </div>

  <div class="card">
    <h2>Comparativo entre grupos</h2>
    <table>
      <thead>
        <tr>
          <th>Grupo</th><th>Compradores/dia</th><th>GMV total</th>
          <th>Cashback total</th><th>Margem líquida</th><th>Margem %</th>
          <th>ROI cashback</th><th>Ticket médio</th><th>Cashback %</th>
        </tr>
      </thead>
      <tbody>{tabela_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Testes estatísticos</h2>
    {stat_cards}
  </div>

  <div class="card chart">
    <h2>Visualizações</h2>
    <img src="{chart_path}" alt="Gráficos do teste A/B">
  </div>

</div>
<footer>Méliuz · Time de Growth · Análise A/B Automatizada</footer>
</body>
</html>
"""


def fmt_brl(v):
    return f"R$ {v:,.0f}".replace(",", "X").replace(".", ",").replace("X", ".")


def render_html(df, metrics, stat_tests, decision, parceiro, chart_path, out_dir):
    periodo = f"{df['Data'].min().date()} a {df['Data'].max().date()}"
    vencedor = decision["vencedor"]
    n_grupos = len(metrics)

    rows = ""
    for _, r in metrics.iterrows():
        is_win = r["Grupos de usuários"] == vencedor
        is_drop = r["margem_pct"] <= 0
        cls = ' class="win"' if is_win else (' class="drop"' if is_drop else "")
        badge = (f'<span class="badge badge-g">vencedor</span>' if is_win
                 else f'<span class="badge badge-r">descartado</span>' if is_drop else "")
        rows += (
            f'<tr{cls}>'
            f'<td>{r["Grupos de usuários"]}{badge}</td>'
            f'<td>{r["compradores_media"]:.1f}</td>'
            f'<td>{fmt_brl(r["vendas_total"])}</td>'
            f'<td>{fmt_brl(r["cashback_total"])}</td>'
            f'<td>{fmt_brl(r["margem_liquida"])}</td>'
            f'<td>{r["margem_pct"]:.2f}%</td>'
            f'<td>{r["roi_cashback"]:.2f}x</td>'
            f'<td>{fmt_brl(r["ticket_medio"])}</td>'
            f'<td>{r["cashback_pct_vendas"]:.2f}%</td>'
            f'</tr>\n'
        )

    stat_html = ""
    for key, val in stat_tests.items():
        sig_cls  = "ok"  if val["significativo"] else "nok"
        sig_txt  = "Significativo (p &lt; 0.05)" if val["significativo"] else "Não significativo (p &ge; 0.05)"
        if "ANOVA" in key:
            stat_html += (
                f'<div class="stat-item"><strong>ANOVA — comparação geral</strong>'
                f'F = {val["f_stat"]} &nbsp;|&nbsp; p = {val["p_value"]} &nbsp;|&nbsp;'
                f'<span class="{sig_cls}">{sig_txt}</span></div>'
            )
        else:
            stat_html += (
                f'<div class="stat-item"><strong>T-Test Welch — {key}</strong>'
                f't = {val["t_stat"]} &nbsp;|&nbsp; p = {val["p_value"]} &nbsp;|&nbsp;'
                f"Cohen's d = {val['cohen_d']} &nbsp;|&nbsp;"
                f'<span class="{sig_cls}">{sig_txt}</span></div>'
            )

    alertas = ""
    for nota in decision["stat_notas"]:
        cls = "alert alert-danger" if "descartado" in nota.lower() else "alert alert-warn"
        alertas += f'<div class="{cls}">{nota}</div>'

    html = HTML_TEMPLATE.format(
        parceiro=parceiro,
        periodo=periodo,
        n_grupos=n_grupos,
        data_geracao=datetime.now().strftime("%d/%m/%Y %H:%M"),
        vencedor=vencedor,
        recomendacao=decision["recomendacao"],
        confianca=decision["confianca"],
        compradores_media=decision["compradores_media"],
        margem_pct=decision["margem_pct"],
        roi_cashback=decision["roi_cashback"],
        cashback_pct=decision["cashback_pct"],
        tabela_rows=rows,
        stat_cards=stat_html,
        alertas_stat=alertas,
        chart_path=chart_path.name,
    )

    report_path = out_dir / f"relatorio_{parceiro.lower().replace(' ', '_')}.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# ─────────────────────────────────────────────
# 7. CSV CONSOLIDADO
# ─────────────────────────────────────────────

def append_to_log(decision, metrics, parceiro, periodo, log_path: Path):
    row = {
        "nome_teste": f"Teste A/B — {parceiro}",
        "parceiro": parceiro,
        "periodo": periodo,
        "n_grupos": len(metrics),
        "grupos": " | ".join(metrics["Grupos de usuários"].tolist()),
        "vencedor": decision["vencedor"],
        "margem_pct_vencedor": decision["margem_pct"],
        "roi_cashback_vencedor": decision["roi_cashback"],
        "compradores_media_vencedor": decision["compradores_media"],
        "cashback_pct_vencedor": decision["cashback_pct"],
        "confianca_estatistica": decision["confianca"],
        "decisao": decision["recomendacao"],
        "data_analise": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    df_row = pd.DataFrame([row])
    if log_path.exists():
        df_log = pd.concat([pd.read_csv(log_path), df_row], ignore_index=True)
    else:
        df_log = df_row
    df_log.to_csv(log_path, index=False)


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

def main(csv_path: str, output_dir: str = "reports", log_path: str = "output/ab_tests_log.csv", verbose: bool = False):
    path = Path(csv_path)
    if not path.exists():
        print(f"Arquivo não encontrado: {csv_path}")
        sys.exit(1)

    out_dir = Path(output_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    log_p = Path(log_path)
    log_p.parent.mkdir(exist_ok=True, parents=True)

    def log(msg):
        if verbose:
            print(msg)

    log(f"\nCarregando: {path.name}")
    df = load_dataset(str(path))
    parceiro = df["Parceiro"].iloc[0]
    grupos = sorted(df["Grupos de usuários"].unique())
    periodo = f"{df['Data'].min().date()} a {df['Data'].max().date()}"
    log(f"{parceiro} | {len(grupos)} grupos | {len(df)} linhas | {periodo}")

    metrics   = compute_metrics(df)
    stat_tests = statistical_tests(df, grupos)
    decision   = decide(metrics, stat_tests, parceiro)
    chart_path = make_charts(df, metrics, parceiro, out_dir)
    report_path = render_html(df, metrics, stat_tests, decision, parceiro, chart_path, out_dir)
    append_to_log(decision, metrics, parceiro, periodo, log_p)

    print(f"[{parceiro}] Decisão: {decision['vencedor']} | Margem: {decision['margem_pct']}% | ROI: {decision['roi_cashback']}x | Confiança: {decision['confianca']}")
    log(f"Relatório: {report_path}")
    log(f"Gráficos:  {chart_path}")
    log(f"Log:       {log_p}\n")


if __name__ == "__main__":
    import argparse

    # ── Rodar direto no PyCharm (sem argumentos) ──────────────────
    # Detecta se está sendo executado sem args (ex: botão Run do IDE)
    # e nesse caso processa todos os CSVs em data/ automaticamente.
    _default_run = len(sys.argv) == 1

    parser = argparse.ArgumentParser(description="Analisador de Testes A/B — Méliuz Growth")
    parser.add_argument("csv_file", nargs="?")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output-dir", "-o", default="reports")
    parser.add_argument("--output-csv", default="output/ab_tests_log.csv")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    # Resolve o diretório raiz do projeto (onde fica a pasta data/)
    # independente de onde o script está localizado
    _script_dir = Path(__file__).resolve().parent
    _project_root = _script_dir
    # Sobe até encontrar a pasta data/ (compatível com src/projmlz/analyze.py)
    for _ in range(3):
        if (_project_root / "data").exists():
            break
        _project_root = _project_root.parent

    _data_dir    = _project_root / "data"
    _output_dir  = args.output_dir if not _default_run else str(_project_root / "reports")
    _output_csv  = args.output_csv if not _default_run else str(_project_root / "output" / "ab_tests_log.csv")
    _verbose     = args.verbose or _default_run

    if _default_run or args.all:
        csv_files = sorted(_data_dir.glob("dataset_*.csv"))
        if not csv_files:
            print(f"Nenhum CSV encontrado em {_data_dir}/")
            sys.exit(1)
        print(f"Modo automático: {len(csv_files)} datasets encontrados em {_data_dir}")
    else:
        csv_files = [Path(args.csv_file)]

    for f in csv_files:
        main(str(f), output_dir=_output_dir, log_path=_output_csv, verbose=_verbose)

    print("\nConcluído! Relatórios em:", _output_dir)