# Méliuz — Analisador de Testes A/B de Cashback

Solução reutilizável para análise automática de testes A/B de cashback. Recebe qualquer CSV no schema padrão do time de Growth e retorna relatório completo com decisão acionável.

---

## Estrutura

```
projmlz/
├── src/projmlz/
│   └── analyze.py              # Lógica principal
├── data/                       # CSVs de entrada
├── reports/                    # Relatórios gerados (HTML + PNG)
├── output/ab_tests_log.csv     # Log consolidado
├── pyproject.toml
└── README.md
```

---

## Setup

```bash
git clone <repo>
cd projmlz
uv sync
```

---

## Como usar

**Rodar direto no PyCharm** (sem argumentos): processa todos os CSVs em `data/` automaticamente.

**Via terminal:**
```bash
python src/projmlz/analyze.py                                 # todos (automático)
python src/projmlz/analyze.py data/dataset_01_parceiroA.csv   # um dataset
python src/projmlz/analyze.py --all --verbose                 # com logs
```

---

## O que é gerado

| Arquivo | Descrição |
|---|---|
| `reports/relatorio_<parceiro>.html` | Relatório completo para gestor |
| `reports/charts_<parceiro>.png` | Gráficos de série temporal e métricas |
| `output/ab_tests_log.csv` | Log acumulado de todos os testes |

---

## Metodologia de decisão

Pontuação ponderada por 4 métricas:

| Métrica | Peso |
|---|---|
| Margem líquida % | 3 |
| ROI do cashback | 2 |
| Compradores médios/dia | 2 |
| Ticket médio | 1 |

Grupos com **margem ≤ 0%** são descartados automaticamente.

Testes estatísticos: T-Test de Welch, ANOVA (3+ grupos), Cohen's d.

---

## Resultados

| Parceiro | Vencedor | Margem | ROI Cashback | Confiança |
|---|---|---|---|---|
| Parceiro A | Grupo 1 | 7,22% | 24,0x | Moderada |
| Parceiro B | Grupo 1 | 7,00% | 25,0x | Alta |
| Parceiro C | Grupo 1 | 2,00% | 20,0x | Moderada* |

*Parceiro C: Grupo 2 descartado — cashback = comissão em todos os dias (margem zero).