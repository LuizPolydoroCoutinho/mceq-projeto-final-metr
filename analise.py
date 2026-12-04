"""Projeto Final MCEQ 12576 - PUC-Campinas - 2o sem. 2026.

Analise da base publica do ECR do METR (Becker et al., 2025):
dados brutos -> dados limpos -> descritiva, teste confirmatorio, efeito, IC, figura
e analises exploratorias.

Uso:  python analise.py <caminho/data_complete.csv> <pasta_saida>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.05
entrada = Path(sys.argv[1])
saida = Path(sys.argv[2])
saida.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1. limpeza
bruto = pd.read_csv(entrada)
df = bruto.copy()
n_bruto = len(df)
n_sem_revisao = int(df["post_review_implementation_time"].isna().sum())

# Imputacao identica a dos autores originais (regression.py do METR):
# tempo pos-revisao ausente = media do grupo de tratamento.
medias_rev = (df.dropna(subset=["post_review_implementation_time"])
                .groupby("ai_treatment")["post_review_implementation_time"].mean())
faltantes = df["post_review_implementation_time"].isna()
df.loc[faltantes, "post_review_implementation_time"] = df.loc[faltantes, "ai_treatment"].map(medias_rev)
df["tempo_total"] = df["initial_implementation_time"] + df["post_review_implementation_time"]
df["log_tempo"] = np.log(df["tempo_total"])
df["grupo"] = df["ai_treatment"].map({1.0: "IA permitida", 0.0: "IA proibida"})
assert (df["tempo_total"] > 0).all()
df.to_csv(saida / "dados_limpos.csv", index=False)

ia = df[df.ai_treatment == 1]
sem = df[df.ai_treatment == 0]

# ------------------------------------------------------------ 2. descritiva
def desc(x):
    return {"n": int(len(x)), "media": float(x.mean()), "dp": float(x.std(ddof=1)),
            "mediana": float(x.median()), "q1": float(x.quantile(.25)),
            "q3": float(x.quantile(.75)), "min": float(x.min()), "max": float(x.max()),
            "media_geom": float(np.exp(np.log(x).mean()))}

descritiva = {
    "tempo_total": {"IA": desc(ia.tempo_total), "SEM": desc(sem.tempo_total)},
    "tempo_previsto_sem_ia": {"IA": desc(ia.predicted_time_no_ai), "SEM": desc(sem.predicted_time_no_ai)},
}

# ---------------------------------------------- 3. pressupostos (diagnostico)
shapiro = {
    "bruto_IA": float(stats.shapiro(ia.tempo_total).pvalue),
    "bruto_SEM": float(stats.shapiro(sem.tempo_total).pvalue),
    "log_IA": float(stats.shapiro(ia.log_tempo).pvalue),
    "log_SEM": float(stats.shapiro(sem.log_tempo).pvalue),
}
levene_log = float(stats.levene(ia.log_tempo, sem.log_tempo, center="median").pvalue)

# ------------------------------------- 4. teste confirmatorio: Welch em ln(t)
w = stats.ttest_ind(ia.log_tempo, sem.log_tempo, equal_var=False)
ci_log = w.confidence_interval(confidence_level=1 - ALPHA)
dif_log = float(ia.log_tempo.mean() - sem.log_tempo.mean())
razao = float(np.exp(dif_log))
razao_ic = (float(np.exp(ci_log.low)), float(np.exp(ci_log.high)))

# tamanho de efeito: g de Hedges na escala log
n1, n2 = len(ia), len(sem)
s_p = np.sqrt(((n1 - 1) * ia.log_tempo.var(ddof=1) + (n2 - 1) * sem.log_tempo.var(ddof=1)) / (n1 + n2 - 2))
d = dif_log / s_p
J = 1 - 3 / (4 * (n1 + n2) - 9)
g = float(J * d)
se_d = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
g_ic = (float(J * (d - 1.96 * se_d)), float(J * (d + 1.96 * se_d)))

# teste alternativo (pre-definido): Mann-Whitney + A12 de Vargha-Delaney
mw = stats.mannwhitneyu(ia.tempo_total, sem.tempo_total, alternative="two-sided")
a12 = float(mw.statistic / (n1 * n2))

# ---------------------------------------------------- 5. analises exploratorias
# E1: pareamento por desenvolvedor (bloco) - media de ln(t) por dev e condicao
por_dev = df.groupby(["dev_id", "ai_treatment"])["log_tempo"].mean().unstack()
por_dev = por_dev.dropna()
dif_dev = por_dev[1.0] - por_dev[0.0]
wil = stats.wilcoxon(dif_dev)
e1 = {"n_devs": int(len(dif_dev)), "mediana_razao": float(np.exp(dif_dev.median())),
      "devs_mais_lentos_com_ia": int((dif_dev > 0).sum()), "p_wilcoxon": float(wil.pvalue)}

# E2: regressao dos autores ln(t) ~ IA + ln(previsto_sem_IA), OLS com numpy
X = np.column_stack([np.ones(len(df)), df.ai_treatment, np.log(df.predicted_time_no_ai)])
y = df.log_tempo.values
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
sigma2 = res @ res / (len(y) - X.shape[1])
se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
z = stats.norm.ppf(0.975)
e2 = {"efeito": float(np.exp(beta[1]) - 1),
      "ic": (float(np.exp(beta[1] - z * se[1]) - 1), float(np.exp(beta[1] + z * se[1]) - 1)),
      "p": float(2 * stats.t.sf(abs(beta[1] / se[1]), len(y) - 3))}

# E3: sensibilidade - so o tempo inicial (sem imputacao)
w3 = stats.ttest_ind(np.log(ia.initial_implementation_time), np.log(sem.initial_implementation_time), equal_var=False)
c3 = w3.confidence_interval()
e3 = {"razao": float(np.exp(np.log(ia.initial_implementation_time).mean() - np.log(sem.initial_implementation_time).mean())),
      "ic": (float(np.exp(c3.low)), float(np.exp(c3.high))), "p": float(w3.pvalue)}

# E4: equilibrio da randomizacao no tempo previsto (checagem)
w4 = stats.ttest_ind(np.log(ia.predicted_time_no_ai), np.log(sem.predicted_time_no_ai), equal_var=False)

# Poder (a posteriori, apenas descritivo): teste t bilateral, alpha=0,05, n1/n2 observados
def poder(d_alvo):
    gl = n1 + n2 - 2
    nc = d_alvo * np.sqrt(n1 * n2 / (n1 + n2))
    tc = stats.t.ppf(1 - ALPHA / 2, gl)
    return float(stats.nct.sf(tc, gl, nc) + stats.nct.cdf(-tc, gl, nc))
d_grid = np.arange(0.05, 1.0, 0.001)
d_80 = float(d_grid[np.argmax([poder(x) >= 0.80 for x in d_grid])])
poder_info = {"dp_log_combinado": float(s_p), "poder_d_obs": poder(d),
              "d_min_80": d_80, "razao_min_80": float(np.exp(d_80 * s_p))}

resultados = {
    "poder": poder_info,
    "n_bruto": n_bruto, "n_sem_revisao_imputados": n_sem_revisao, "n_excluidos": 0,
    "medias_revisao_usadas": {str(k): float(v) for k, v in medias_rev.items()},
    "descritiva": descritiva, "shapiro": shapiro, "levene_log": levene_log,
    "welch": {"t": float(w.statistic), "gl": float(w.df), "p": float(w.pvalue),
              "dif_log": dif_log, "razao_medias_geom": razao, "razao_ic95": razao_ic},
    "hedges_g": g, "hedges_g_ic95": g_ic,
    "mann_whitney": {"U": float(mw.statistic), "p": float(mw.pvalue), "A12": a12},
    "E1_pareado_por_dev": e1, "E2_regressao_autores": e2, "E3_tempo_inicial": e3,
    "E4_balanco_previsto_p": float(w4.pvalue),
}
(saida / "resultados.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False))

# ------------------------------------------------------------------ 6. figura
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.3, 2.2), dpi=300)
rng = np.random.default_rng(2026)  # apenas para o jitter visual dos pontos
grupos = [("IA proibida", sem, "#4C72B0"), ("IA permitida", ia, "#DD8452")]
for i, (nome, g_df, cor) in enumerate(grupos):
    x = i + rng.uniform(-0.18, 0.18, len(g_df))
    ax.scatter(x, g_df.tempo_total, s=5, alpha=0.35, color=cor, linewidths=0)
    ax.boxplot(g_df.tempo_total, positions=[i], widths=0.5, showfliers=False,
               medianprops={"color": "black"}, whiskerprops={"linewidth": .8},
               boxprops={"linewidth": .8}, capprops={"linewidth": .8})
    m = g_df.log_tempo.mean()
    se_m = g_df.log_tempo.std(ddof=1) / np.sqrt(len(g_df))
    tcrit = stats.t.ppf(0.975, len(g_df) - 1)
    ax.errorbar(i + 0.36, np.exp(m), yerr=[[np.exp(m) - np.exp(m - tcrit * se_m)], [np.exp(m + tcrit * se_m) - np.exp(m)]],
                fmt="D", color="black", markersize=3, capsize=2, linewidth=.8)
ax.set_yscale("log")
ax.set_yticks([5, 10, 30, 60, 120, 300, 600])
ax.set_yticklabels(["5", "10", "30", "60", "120", "300", "600"])
ax.set_xticks([0, 1])
ax.set_xticklabels([f"IA proibida (n={n2})", f"IA permitida (n={n1})"])
ax.set_ylabel("Tempo total por issue (min, escala log)")
ax.set_xlim(-0.6, 1.6)
ax.grid(axis="y", linewidth=.3, alpha=.5)
fig.tight_layout()
fig.savefig(saida / "figura1.png")
print(json.dumps(resultados, indent=2, ensure_ascii=False))
