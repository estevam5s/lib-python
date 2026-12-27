<div align="center">
  <img src="assets/bizanalyticsai-logo.svg" alt="BizAnalyticsAI" width="180">
  <h1>BizAnalyticsAI</h1>
  <p><strong>Biblioteca Python para an&aacute;lise de dados, intelig&ecirc;ncia de neg&oacute;cios e modelagem anal&iacute;tica aplicada a cen&aacute;rios reais.</strong></p>
  <p>
    <a href="https://pypi.org/project/bizanalyticsai/"><img src="https://img.shields.io/pypi/v/bizanalyticsai.svg" alt="PyPI"></a>
    <a href="https://pypi.org/project/bizanalyticsai/"><img src="https://img.shields.io/pypi/pyversions/bizanalyticsai.svg" alt="Python"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0f172a.svg" alt="MIT"></a>
  </p>
</div>

---

## Visao Geral

O `bizanalyticsai` e uma biblioteca focada em analise de dados de negocio, com API pensada para uso local em Python e em automacoes via CLI. O projeto agrupa leitura de dados, limpeza, estatistica descritiva, indicadores financeiros, simulacao de Monte Carlo, analise de coorte, segmentacao, deteccao de anomalias, previsao de series temporais, analise de mercado e geracao de relatorios.

O repositorio ja contem:

- biblioteca Python empacotada em [`bizanalyticsai/`](bizanalyticsai)
- exemplos funcionais em [`examples/`](examples)
- testes automatizados em [`tests/`](tests)
- artefatos de distribuicao em [`dist/`](dist)
- relatorios HTML gerados localmente em [`financial_report.html`](financial_report.html) e [`relatorio_clientes.html`](relatorio_clientes.html)
- dataset de apoio em [`dados.csv`](dados.csv)

Isso significa que o projeto existe de forma concreta como biblioteca instalavel, com codigo-fonte, testes, exemplos e pacote wheel/tar.gz prontos para uso local.

---

## Para Que Serve

Esta biblioteca foi desenhada para times de dados, produto, operacoes, growth, financeiro e founders que precisam:

- carregar dados de negocio a partir de CSV, JSON, Excel, Parquet, SQL ou dicionarios
- higienizar bases e padronizar colunas antes da analise
- obter perfil, qualidade e estatisticas descritivas rapidamente
- calcular KPIs como MRR, ARR, margem, LTV, CAC, payback, runway e churn
- rodar simulacoes financeiras com Monte Carlo
- montar tabelas de retencao e receita por coorte
- segmentar clientes com RFM e clustering
- identificar anomalias em bases tabulares e series temporais
- prever tendencia e valores futuros em series temporais
- comparar negocio com benchmarks de mercado
- gerar relatorios HTML, Markdown e JSON automaticamente

---

## Tecnologias Utilizadas

O projeto e construído principalmente com:

- `Python 3.9+`
- `pandas`
- `numpy`
- `scipy`
- `scikit-learn`
- `statsmodels`
- `matplotlib`
- `plotly`
- `typer`
- `rich`
- `pydantic`
- `jinja2`
- `openpyxl`
- `pyarrow`

Dependencias opcionais:

- `bizanalyticsai[supabase]` para leitura via Supabase
- `bizanalyticsai[dev]` para testes, lint e qualidade
- `bizanalyticsai[full]` para stack expandida de modelagem

---

## Estrutura Do Projeto

```text
.
├── bizanalyticsai/
│   ├── clean/        # limpeza, normalizacao, encoding e outliers
│   ├── core/         # BizFrame e Pipeline
│   ├── finance/      # KPIs, churn, cohort, Monte Carlo
│   ├── io/           # leitura de dados
│   ├── market/       # TAM/SAM/SOM, benchmarks e score de sucesso
│   ├── ml/           # clustering, RFM e anomalias
│   ├── report/       # geracao de relatorios
│   ├── stats/        # estatistica descritiva e correlacao
│   ├── timeseries/   # forecast, tendencia e sazonalidade
│   ├── viz/          # namespace de visualizacao
│   └── cli.py        # comando bizai
├── examples/         # exemplos de uso
├── tests/            # testes automatizados
├── dist/             # artefatos de build
├── dados.csv         # base exemplo
└── README.md
```

---

## Principais Recursos

### 1. Entrada de dados

- `read_csv`
- `read_json`
- `read_excel`
- `read_parquet`
- `read_sql`
- `read_dict`
- `read_supabase` no modulo `bizanalyticsai.io`

### 2. Preparacao e qualidade

- `clean`
- `fill_missing`
- `remove_outliers`
- `normalize`
- `encode`
- `BizFrame.profile()`
- `BizFrame.quality()`

### 3. Estatistica e diagnostico

- `describe`
- `correlation_matrix`
- `distribution`
- `percentiles`
- `group_stats`
- `compare_groups`

### 4. Analise financeira

- `calc_mrr`
- `calc_arr`
- `calc_ltv`
- `calc_ltv_cac`
- `calc_payback`
- `calc_gross_margin`
- `calc_burn_rate`
- `calc_runway`
- `kpis`
- `churn`
- `break_even`
- `roi`

### 5. Simulacao e coortes

- `montecarlo`
- `sensitivity_analysis`
- `simulate_paths`
- `histogram_bins`
- `cohort_retention`
- `cohort_revenue`
- `ltv_by_cohort`
- `cohort_summary`

### 6. Machine learning aplicado

- `cluster`
- `cluster_full`
- `find_optimal_k`
- `rfm_segments`
- `detect_anomalies`
- `time_series_anomalies`

### 7. Series temporais

- `trend`
- `decompose`
- `forecast`
- `seasonality`
- `growth_rate`

### 8. Mercado e posicionamento

- `tam_sam_som`
- `benchmark_compare`
- `success_probability`
- `benchmarks_all`

### 9. Relatorios

- `report.html`
- `report.markdown`
- `report.to_json`
- `report.summary_report`

---

## Instalacao

Instalacao basica via PyPI:

```bash
pip install bizanalyticsai
```

Instalacao com conectores Supabase:

```bash
pip install "bizanalyticsai[supabase]"
```

Instalacao completa:

```bash
pip install "bizanalyticsai[full]"
```

Uso local a partir deste repositorio:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

Para ambiente de desenvolvimento:

```bash
pip install -e ".[dev]"
```

Gerando a biblioteca localmente:

```bash
python -m build
```

Os pacotes gerados ficam em `dist/` e podem ser instalados localmente com:

```bash
pip install dist/bizanalyticsai-1.0.2-py3-none-any.whl
```

---

## Inicio Rapido

```python
import bizanalyticsai as bai

df = bai.read_csv("dados.csv")
df = bai.clean(df)

perfil = df.profile()
print(perfil["shape"])

desc = bai.describe(df)
print(desc.summary.head())
```

Exemplo com indicadores financeiros:

```python
import bizanalyticsai as bai

df = bai.read_csv("dados.csv")
df = bai.clean(df)

kpis = bai.finance.kpis(
    df,
    revenue_col="revenue",
    cost_col="cost",
    customer_col="customer_id",
    date_col="date",
    cac=350,
    monthly_churn_pct=4.5,
    cash_balance=500_000,
)

print(kpis.summary())
print(kpis.is_investable())
```

Exemplo com simulacao de Monte Carlo:

```python
import bizanalyticsai as bai

resultado = bai.finance.montecarlo(
    initial_revenue=50_000,
    growth_pct=8,
    fixed_costs=20_000,
    variable_cost_pct=25,
    initial_investment=300_000,
    months=24,
    iterations=10_000,
    seed=42,
)

print(resultado.summary())
```

Exemplo com forecast:

```python
import bizanalyticsai as bai

df = bai.read_csv("dados.csv")
serie = (
    bai.clean(df)
    .set_index("date")["revenue"]
    .resample("ME")
    .sum()
    .fillna(0)
)

previsao = bai.timeseries.forecast(serie, horizon=6, method="holtwinters")
print(previsao.forecast)
```

---

## Como Utilizar No Dia A Dia

Fluxo recomendado:

1. carregar a base com `read_csv`, `read_excel`, `read_parquet` ou outra funcao de I/O
2. aplicar `clean`, `fill_missing` e `remove_outliers`
3. inspecionar com `profile`, `quality` e `describe`
4. escolher os modulos analiticos necessarios: `finance`, `ml`, `timeseries` ou `market`
5. consolidar resultados em `report.summary_report`, `report.html`, `report.markdown` ou `report.to_json`

Quando usar cada modulo:

- `core` quando quiser enriquecer o DataFrame com metodos de negocio
- `clean` quando a dor principal for padronizacao e preparacao dos dados
- `stats` para analise exploratoria e correlacoes
- `finance` para modelagem de negocio, unidade economica e risco
- `ml` para segmentacao e deteccao de comportamento anomalo
- `timeseries` para previsao e leitura de tendencia
- `market` para sizing, benchmark e score de viabilidade
- `report` para materializar a analise em documento

---

## API Principal

### `BizFrame`

`BizFrame` herda de `pandas.DataFrame` e adiciona metodos utilitarios:

- `profile()`
- `quality()`
- `segment()`
- `top()`
- `growth()`
- `anomalies()`
- `rolling_kpi()`
- `to_biz_dict()`
- `chunks()`
- `apply_pipeline()`

### `Pipeline`

O `Pipeline` permite montar fluxos declarativos:

```python
from bizanalyticsai import Pipeline, read_csv, clean, normalize

resultado = (
    Pipeline("etl_vendas", verbose=False)
    .read(read_csv, "dados.csv")
    .step("clean", clean)
    .step("normalize", normalize, cols=["revenue"], method="minmax")
    .filter("revenue > 0")
    .select("customer_id", "revenue", "cost", "date")
    .limit(1000)
    .run()
)
```

---

## Linha De Comando

O projeto expõe o comando `bizai`:

```bash
bizai profile dados.csv
bizai report dados.csv --output report.html --title "Analise de Vendas"
bizai montecarlo --revenue 50000 --growth 8 --fixed-costs 20000 --investment 300000 --months 24
bizai version
```

Comandos disponiveis no codigo atual:

- `bizai profile`
- `bizai report`
- `bizai montecarlo`
- `bizai version`

---

## Scripts E Arquivos Relevantes

Arquivos importantes para quem for estudar ou evoluir o projeto:

- `pyproject.toml`: metadados do pacote, dependencias, extras, entrypoint e configuracao de testes
- `examples/financial_analysis.py`: demonstra KPIs, Monte Carlo, churn, coorte e relatorio
- `examples/market_analysis.py`: demonstra benchmarks, clustering, anomalias e forecast
- `tests/test_core.py`: cobre `BizFrame` e `Pipeline`
- `tests/test_stats.py`: cobre limpeza, estatistica e ML
- `tests/test_finance.py`: cobre KPIs, Monte Carlo e cohort
- `CHANGELOG.md`: historico de versoes
- `LICENSE`: licenca MIT

---

## Ferramentas E Saidas Geradas

O projeto nao e apenas codigo-fonte. Ele tambem gera artefatos concretos:

- pacote wheel em `dist/bizanalyticsai-1.0.2-py3-none-any.whl`
- pacote fonte em `dist/bizanalyticsai-1.0.2.tar.gz`
- relatorios HTML como `financial_report.html`
- relatorios HTML como `relatorio_clientes.html`

Isso reforca que a biblioteca ja pode ser instalada e consumida localmente sem depender de implementacao futura.

---

## Exemplo De Analise Completa

```python
import bizanalyticsai as bai

df = bai.read_csv("dados.csv")
df = bai.clean(df)

qualidade = df.quality()
estatisticas = bai.describe(df)

anomalias = bai.ml.detect_anomalies(
    df,
    cols=["revenue", "cost"],
    method="isolation_forest",
    contamination=0.05,
)

coorte = bai.finance.cohort_retention(df, "customer_id", "date", "M")

relatorio = bai.report.summary_report(
    df,
    title="Resumo Executivo",
    output="report.html",
)
```

Esse fluxo cobre ingestao, limpeza, diagnostico, deteccao de anomalias, leitura de retencao e geracao de entrega final.

---

## Testes E Qualidade

Executar testes:

```bash
pytest --override-ini addopts=''
```

Lint:

```bash
ruff check .
```

Type checking:

```bash
mypy bizanalyticsai
```

Observacao: o `pyproject.toml` define `pytest-cov` em `addopts`. Se o plugin nao estiver instalado no ambiente, use o comando acima com `--override-ini addopts=''` ou instale as dependencias de desenvolvimento com `pip install -e ".[dev]"`.

---

## Publicacao E Build

Build local:

```bash
python -m build
```

Upload manual:

```bash
twine upload dist/*
```

O projeto tambem define o script de distribuicao:

```toml
[project.scripts]
bizai = "bizanalyticsai.cli:app"
```

---

## Casos De Uso Reais

Este projeto faz sentido para cenarios como:

- analise de churn e LTV de carteiras de clientes
- avaliacao de viabilidade financeira de produtos ou startups
- simulacao de risco com cenarios pessimista, base e otimista
- acompanhamento de receita e margem por periodo
- analise de retencao por cohort
- segmentacao de clientes por comportamento de compra
- deteccao de outliers em receita, CAC, pedidos ou operacoes
- previsao de faturamento em series historicas
- comparacao com benchmarks setoriais

---

## Limitacoes Atuais

Para manter o README fiel ao codigo atual, vale registrar alguns pontos:

- o namespace `viz` existe, mas a implementacao exposta neste repositorio e minima em comparacao aos demais modulos
- a CLI atual trabalha com `CSV`, `Excel`, `Parquet` e `JSON` no perfil, e com fluxo resumido no comando de relatorio
- o modulo de relatorios e forte para HTML, Markdown e JSON, mas nao existe exportacao nativa para PDF no codigo atual

---

## Licenca

Distribuido sob a licenca MIT. Consulte [`LICENSE`](LICENSE).

---

## Referencias Do Projeto

- Homepage: <https://bizanalyticsai.com.br>
- Repositorio: <https://github.com/bizanalyticsai/bizanalyticsai-python>
- Documentacao: <https://docs.bizanalyticsai.com.br>
- Issues: <https://github.com/bizanalyticsai/bizanalyticsai-python/issues>
