# LSTM-Previsão-de-Carteira

Projeto para montar carteiras utilizando previsões de retorno via LSTM, volatilidade via GARCH e otimização de Markowitz. Consulte `portfolio_lstm_garch.py` para executar o pipeline principal com os parâmetros desejados.

## Executando tarefas do QuantStock

Atendendo ao pedido "roda esse https://github.com/MXGao-A/QuantStock.git", o repositório agora oferece um utilitário que clona e executa partes essenciais do projeto [QuantStock](https://github.com/MXGao-A/QuantStock).

1. Instale as dependências necessárias:

   ```bash
   pip install -r requirements.txt
   ```

   O fluxo de download do QuantStock também depende de pacotes como `tqdm`, `stockstats` e `scikit-learn` (todos listados em `requirements.txt`). Caso o QuantStock relate módulos ausentes durante a execução, instale-os manualmente.

2. Faça o download dos dados desejados utilizando o script auxiliar:

   ```bash
   python scripts/run_quantstock.py download-data \
       --datasets DOW30 \
       --ticker-overrides DOW30:AAPL,MSFT \
       --start 2020-01-01 --end 2020-12-31
   ```

   O comando acima clona (ou atualiza) o repositório QuantStock em `.external/QuantStock`, reduz o universo de ativos para AAPL e MSFT e salva os arquivos processados no diretório padrão do projeto externo.

### Opções disponíveis

- `--datasets`: lista separada por vírgulas com os conjuntos suportados (`DOW30`, `NASQ100`, `SSE50`).
- `--ticker-overrides`: restringe os tickers de um conjunto específico usando o formato `DATASET:TICKER1,TICKER2`.
- `--start`/`--end`: limita o intervalo de datas processado.
- `--output-dir`: define onde os arquivos do QuantStock serão gravados.
- `--repo-dir`: localização local do clone do QuantStock (padrão: `.external/QuantStock`).

Consulte `python scripts/run_quantstock.py --help` para ver todas as opções disponíveis.
