# IA generativa e tempo de resolução de issues em código maduro

Projeto Final – 12576 Métodos de Computação Experimental e Quantitativa (PUC-Campinas, 2º sem. 2026)
Equipe: Rafael Fabrini, Eduardo Neves de Aguiar, Luiz Antonio Polydoro

## Pergunta
Em repositórios de código aberto maduros, permitir assistentes de IA generativa altera o tempo que
desenvolvedores experientes levam para resolver uma issue, em comparação com proibir o uso?

H0: μ_IA = μ_SEM (médias de ln do tempo total) · H1 (bilateral): μ_IA ≠ μ_SEM · α = 0,05

## Dados (não redistribuídos: a base não declara licença)
- Fonte: METR, *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity*
  (Becker et al., 2025, arXiv:2507.09089)
- Repositório: https://github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs
- Arquivo: `data_complete.csv`, commit `7ff2d76` (23/02/2026), acesso em 01/12/2026

## Como reexecutar
```bash
git clone https://github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs dados/brutos/metr
cd dados/brutos/metr && git checkout 7ff2d76 && cd ../../..
pip install -r requirements.txt
python analise.py dados/brutos/metr/data_complete.csv saida
```
Saídas em `saida/`: `dados_limpos.csv`, `resultados.json` (todos os números do artigo) e `figura1.png`.

## requirements.txt (versões usadas)
```
numpy==2.5.3
pandas==3.0.5
scipy==1.18.1
matplotlib==3.11.2
```
Conferência: a análise exploratória E2 reproduz o resultado publicado pelos autores
(+18,8%, IC 95% [1,3%; 39,5%]).
