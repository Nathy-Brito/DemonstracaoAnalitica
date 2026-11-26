"""
Demonstração de análise de 30 dias para o Helper.
Requisitos: pandas, numpy, matplotlib, scikit-learn
Instalação: pip install pandas numpy matplotlib scikit-learn
Execute: python analise_helper.py
Os dados gerados são sintéticos e servem somente para demonstrar o método.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.inspection import permutation_importance

PASTA = Path("resultado_helper")
PASTA.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

datas = pd.date_range("2026-09-30", periods=30, freq="D")
opcoes_exercicio = ["Nenhum", "Caminhada", "Musculação", "Corrida", "Alongamento", "Bicicleta"]
probabilidades = [0.20, 0.25, 0.25, 0.10, 0.12, 0.08]
exercicios = rng.choice(opcoes_exercicio, size=30, p=probabilidades)
sono = np.clip(rng.normal(7.1, 1.05, 30), 4.3, 9.4).round(1)
agua = np.clip(np.round(np.clip(rng.normal(2.0, 0.7, 30), 0.5, 3.7) * 2) / 2, 0.5, 4.0)
medicamento = rng.choice(["Sim", "Não"], size=30, p=[0.83, 0.17])
bonus_exercicio = np.array([{"Nenhum":-0.45,"Caminhada":0.25,"Musculação":0.3,"Corrida":0.35,"Alongamento":0.15,"Bicicleta":0.25}[e] for e in exercicios])
bonus_medicamento = np.where(medicamento == "Sim", 0.18, -0.12)
latente = 0.43*(sono-7) + 0.32*(agua-2) + bonus_exercicio + bonus_medicamento + rng.normal(0,0.85,30)
estado = np.clip(np.rint(3.1 + latente*0.85), 1, 5).astype(int)
disposicao = np.clip(np.rint(3.0 + 0.35*(sono-7) + 0.3*(agua-2) + 0.35*bonus_exercicio + 0.35*(estado-3) + rng.normal(0,0.85,30)),1,5).astype(int)

df = pd.DataFrame({
    "data": datas.strftime("%Y-%m-%d"),
    "disposicao_1a5": disposicao,
    "estado_emocional_1a5": estado,
    "agua_litros": agua,
    "exercicio": exercicios,
    "sono_horas": sono,
    "tomou_medicamento": medicamento
})
df.to_csv(PASTA / "entradas_30_dias.csv", index=False, encoding="utf-8-sig")

# Gráficos individuais e comparação
def salvar_grafico(nome):
    plt.tight_layout()
    plt.savefig(PASTA / nome, dpi=160)
    plt.close()

datas_dt = pd.to_datetime(df["data"])
plt.figure(figsize=(11,5))
plt.plot(datas_dt, df["disposicao_1a5"], marker="o", label="Disposição (1–5)")
plt.plot(datas_dt, df["estado_emocional_1a5"], marker="s", label="Estado emocional (1–5)")
plt.ylim(.5,5.5); plt.yticks(range(1,6)); plt.xlabel("Data"); plt.ylabel("Escala")
plt.title("Disposição e estado emocional ao longo de 30 dias"); plt.legend(); plt.xticks(rotation=45)
salvar_grafico("01_disposicao_emocional.png")

plt.figure(figsize=(9,5))
plt.bar(df["data"].str[5:], df["agua_litros"])
plt.axhline(df["agua_litros"].mean(), linestyle="--", label=f"Média: {df['agua_litros'].mean():.2f} L")
plt.xlabel("Dia (MM-DD)"); plt.ylabel("Água (litros)"); plt.title("Consumo diário de água"); plt.xticks(rotation=60); plt.legend()
salvar_grafico("02_consumo_agua.png")

plt.figure(figsize=(9,5))
plt.bar(df["data"].str[5:], df["sono_horas"])
plt.axhline(df["sono_horas"].mean(), linestyle="--", label=f"Média: {df['sono_horas'].mean():.1f} h")
plt.xlabel("Dia (MM-DD)"); plt.ylabel("Horas de sono"); plt.title("Duração do sono por dia"); plt.xticks(rotation=60); plt.legend()
salvar_grafico("03_sono.png")

contagem_exercicios = df["exercicio"].value_counts().reindex(opcoes_exercicio, fill_value=0)
plt.figure(figsize=(8,5)); plt.bar(contagem_exercicios.index, contagem_exercicios.values)
plt.ylabel("Quantidade de dias"); plt.title("Exercícios registrados em 30 dias"); plt.xticks(rotation=25)
salvar_grafico("04_exercicios.png")

plt.figure(figsize=(6,5))
contagem_medicamento = df["tomou_medicamento"].value_counts().reindex(["Sim","Não"], fill_value=0)
plt.bar(contagem_medicamento.index, contagem_medicamento.values)
plt.ylabel("Quantidade de dias"); plt.title("Registro de uso de medicamento")
salvar_grafico("05_medicamento.png")

colunas = ["disposicao_1a5","estado_emocional_1a5","agua_litros","sono_horas"]
correlacoes = df[colunas].corr()
plt.figure(figsize=(7,6)); imagem = plt.imshow(correlacoes, aspect="auto"); plt.colorbar(imagem, label="Correlação de Pearson")
rotulos = ["Disposição","Estado emocional","Água (L)","Sono (h)"]
plt.xticks(range(4), rotulos, rotation=30, ha="right"); plt.yticks(range(4), rotulos)
for i in range(4):
    for j in range(4):
        plt.text(j, i, f"{correlacoes.iloc[i,j]:.2f}", ha="center", va="center")
plt.title("Correlação entre variáveis numéricas")
salvar_grafico("06_matriz_correlacao.png")
correlacoes.to_csv(PASTA / "matriz_correlacao.csv", encoding="utf-8-sig")

# Prever disposição do dia seguinte com as entradas do dia atual.
# 30 dias geram somente 29 pares (hoje -> amanhã).
df["exercicio_cod"] = pd.Categorical(df["exercicio"], categories=opcoes_exercicio).codes
df["medicamento_cod"] = (df["tomou_medicamento"] == "Sim").astype(int)
features = ["disposicao_1a5","estado_emocional_1a5","agua_litros","sono_horas","exercicio_cod","medicamento_cod"]
X = df[features].iloc[:-1]
y = df["disposicao_1a5"].shift(-1).iloc[:-1].astype(int)

corte = 23
modelo = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=3, random_state=42)
modelo.fit(X.iloc[:corte], y.iloc[:corte])
previsoes_teste = modelo.predict(X.iloc[corte:])
mae = mean_absolute_error(y.iloc[corte:], previsoes_teste)

modelo.fit(X, y)
previsao_proximo_dia = float(modelo.predict(df[features].iloc[-1:])[0])
importancia = permutation_importance(modelo, X, y, n_repeats=30, random_state=42, scoring="neg_mean_absolute_error")
pd.DataFrame({"variavel": features, "importancia": importancia.importances_mean}).sort_values("importancia", ascending=False).to_csv(
    PASTA / "importancia_random_forest.csv", index=False, encoding="utf-8-sig"
)

print("\\nRESUMO DOS 30 DIAS (DADOS SINTÉTICOS)")
print(f"Disposição média: {df['disposicao_1a5'].mean():.2f}/5")
print(f"Estado emocional médio: {df['estado_emocional_1a5'].mean():.2f}/5")
print(f"Água média: {df['agua_litros'].mean():.2f} L/dia")
print(f"Sono médio: {df['sono_horas'].mean():.2f} h/noite")
print("\\nCorrelação com disposição:")
print(correlacoes["disposicao_1a5"].sort_values(ascending=False))
print(f"\\nRandom Forest — previsão exploratória de disposição para o dia seguinte: {previsao_proximo_dia:.2f}/5")
print(f"MAE em teste temporal simples: {mae:.2f} ponto(s) na escala 1–5")
print("\\nArquivos gerados em:", PASTA.resolve())
print("Atenção: dados sintéticos e amostra muito pequena; previsão não é diagnóstico nem resultado clínico.")
