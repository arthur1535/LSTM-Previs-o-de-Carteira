import os, argparse, warnings, json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping
from arch import arch_model
from pypfopt import risk_models, EfficientFrontier, expected_returns, objective_functions, plotting

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# =========================
# Utils
# =========================
def parse_args():
    p = argparse.ArgumentParser(description="Carteira: LSTM para retorno, GARCH para vol, Markowitz para pesos.")
    p.add_argument("--start", type=str, default="2020-01-01", help="Data inicial (YYYY-MM-DD)")
    p.add_argument("--end", type=str, default="", help="Data final (YYYY-MM-DD). Vazio = hoje.")
    p.add_argument("--interval", type=str, default="1d", help="Intervalo (1d, 1wk, 1mo...)")
    p.add_argument("--look_back", type=int, default=60, help="Janela (dias) para sequências LSTM")
    p.add_argument("--epochs", type=int, default=30, help="Épocas LSTM")
    p.add_argument("--batch_size", type=int, default=32, help="Batch LSTM")
    p.add_argument("--lstm_hidden", type=int, default=50, help="Unidades LSTM")
    p.add_argument("--seed", type=int, default=42, help="Semente random")
    p.add_argument("--rf", type=float, default=0.0, help="Taxa livre de risco anual (ex.: 0.06 = 6% a.a.)")
    p.add_argument("--tickers", type=str, default="", help="Lista separada por vírgula. Vazio = padrão carta.")
    p.add_argument("--save_prefix", type=str, default="carteira", help="Prefixo dos arquivos de saída")
    return p.parse_args()

def set_seed(seed: int = 42):
    import random, tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def download_prices(tickers, start, end, interval="1d"):
    data = yf.download(tickers, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"]
    data = data.dropna(how="all")
    return data

def to_returns(prices, kind="log"):
    px = prices.ffill().dropna()
    if kind == "log":
        ret = np.log(px/px.shift(1)).dropna()
    else:
        ret = px.pct_change().dropna()
    return ret

# =========================
# LSTM (univariado por ativo)
# =========================
def build_lstm(input_steps:int, units:int=50):
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(input_steps, 1)),
        Dropout(0.2),
        LSTM(units),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model

def make_sequences(series: np.ndarray, look_back:int):
    X, y = [], []
    for i in range(look_back, len(series)):
        X.append(series[i-look_back:i, 0])
        y.append(series[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y

def lstm_expected_return(asset_returns: pd.Series, look_back:int, epochs:int, batch_size:int, units:int, seed:int):
    """
    Recebe série de retornos diários (ex.: log-returns).
    Treina LSTM para prever o retorno do próximo passo (1-step ahead).
    Retorna o retorno esperado 'mu' (média prevista para o próximo período).
    """
    set_seed(seed)
    values = asset_returns.values.reshape(-1, 1)
    if len(values) < max(look_back+10, 80):
        # muito curto -> fallback: média histórica
        return float(asset_returns.mean())

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = make_sequences(scaled, look_back)
    if len(X) < 20:
        return float(asset_returns.mean())

    # split 80/20
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    model = build_lstm(look_back, units)
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    if len(X_test) > 0:
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=0, callbacks=[es])
    else:
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=0, callbacks=[es])

    # previsão 1-step à frente com última janela
    last_seq = scaled[-look_back:].reshape((1, look_back, 1))
    pred_scaled = model.predict(last_seq, verbose=0)[0,0]
    pred = scaler.inverse_transform(np.array(pred_scaled).reshape(-1,1))[0,0]
    return float(pred)

# =========================
# GARCH(1,1) para vol esperada
# =========================
def garch_vol(asset_returns: pd.Series, annualize_factor:int=252):
    """
    Ajusta GARCH(1,1) e retorna vol anualizada prevista para 1-step ahead.
    Fallback -> desvio padrão histórico anualizado.
    """
    r = (asset_returns - asset_returns.mean()).dropna()
    if len(r) < 180:
        return float(asset_returns.std() * np.sqrt(annualize_factor))
    try:
        am = arch_model(r*100, p=1, q=1, mean="zero", vol="GARCH", dist="normal")
        res = am.fit(disp="off")
        fcast = res.forecast(horizon=1, reindex=False)
        # variância diária prevista em (%)^2 -> converter para retorno diário em 1.0
        sigma_daily_pct = np.sqrt(fcast.variance.values[-1,0])
        sigma_daily = sigma_daily_pct / 100.0
        return float(sigma_daily * np.sqrt(annualize_factor))
    except Exception:
        return float(asset_returns.std() * np.sqrt(annualize_factor))

# =========================
# Matriz de covariância: correlação histórica + vols GARCH
# =========================
def covariance_from_corr_vol(returns: pd.DataFrame, vols_annual: pd.Series, annualize_factor:int=252):
    # correlação histórica dos retornos diários
    corr = returns.corr().fillna(0.0)
    # vols diárias a partir das anuais (σ_annual / sqrt(252))
    vol_daily = vols_annual / np.sqrt(annualize_factor)
    D = np.diag(vol_daily.values)
    cov_daily = D @ corr.values @ D
    cov_daily = pd.DataFrame(cov_daily, index=returns.columns, columns=returns.columns)
    # retorna matriz anualizada (Σ_anual = Σ_diária * 252)
    cov_annual = cov_daily * annualize_factor
    return cov_annual

# =========================
# Main pipeline
# =========================
def main():
    args = parse_args()
    set_seed(args.seed)

    if not args.end:
        args.end = datetime.now().strftime("%Y-%m-%d")

    # Tickers padrão alinhados à carta:
    # Ações BR: EGIE3, BBAS3, KLBN11, CSMG3, WEGE3
    # BDRs: NVDC34 (NVIDIA), EXXO34 (Exxon), GOGL34 (Alphabet)
    # Câmbio: USDBRL=X, EURBRL=X (proteção USD/EUR mencionada)
    # (Você pode customizar via --tickers "EGIE3.SA,BBAS3.SA,...")
    default_tickers = [
        "EGIE3.SA","BBAS3.SA","KLBN11.SA","CSMG3.SA","WEGE3.SA",
        "NVDC34.SA","EXXO34.SA","GOGL34.SA",
        "USDBRL=X","EURBRL=X"
    ]
    if args.tickers.strip():
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = default_tickers

    print(f"Tickers: {tickers}")
    print(f"Período: {args.start} -> {args.end} (interval={args.interval})")

    # 1) Dados de preços
    prices = download_prices(tickers, start=args.start, end=args.end, interval=args.interval).ffill().dropna(how="all")
    # Remover colunas totalmente vazias
    prices = prices.loc[:, prices.notna().sum()>0]
    tickers = list(prices.columns)
    print(f"Dados OK: {prices.shape[0]} linhas x {prices.shape[1]} colunas")

    # 2) Retornos (log)
    rets = to_returns(prices, kind="log")
    rets = rets.dropna(how="any", axis=1)
    tickers = list(rets.columns)

    # 3) Retorno esperado via LSTM (1-step)
    mu_daily = {}
    for t in tickers:
        mu_daily[t] = lstm_expected_return(
            rets[t], look_back=args.look_back,
            epochs=args.epochs, batch_size=args.batch_size,
            units=args.lstm_hidden, seed=args.seed
        )
    mu_daily = pd.Series(mu_daily).rename("mu_daily")

    # Converter para anual (aprox.): μ_anual ≈ μ_diário * 252 (para log-returns)
    mu_annual = mu_daily * 252.0

    # 4) Vol anual via GARCH(1,1)
    vol_annual = {}
    for t in tickers:
        vol_annual[t] = garch_vol(rets[t])
    vol_annual = pd.Series(vol_annual).rename("vol_annual")

    # 5) Σ anual = Corr(hist) ⊙ Vols(GARCH)
    Sigma = covariance_from_corr_vol(rets, vol_annual)

    # 6) Otimização (máx Sharpe)
    #     risk_free_rate anual (args.rf) -> converter pra período dos dados (annualizado já)
    ef = EfficientFrontier(mu_annual, Sigma, weight_bounds=(0.0, 1.0))
    if args.rf != 0.0:
        ef.add_objective(objective_functions.L2_reg, gamma=0.001)  # leve regularização para estabilidade
        ef.max_sharpe(risk_free_rate=args.rf)
    else:
        ef.add_objective(objective_functions.L2_reg, gamma=0.001)
        ef.max_sharpe()
    w = ef.clean_weights()

    # 7) Métricas
    perf = ef.portfolio_performance(verbose=False, risk_free_rate=args.rf)
    exp_ret, exp_vol, sharpe = perf  # todos anualizados
    print("\n=== Pesos Otimizados (Max Sharpe) ===")
    for k,v in w.items():
        if v > 1e-4:
            print(f"{k:>10}: {v:6.2%}")

    print("\n=== Métricas (anual) ===")
    print(f"Retorno esperado: {exp_ret:6.2%}")
    print(f"Volatilidade    : {exp_vol:6.2%}")
    print(f"Sharpe          : {sharpe:6.2f} (rf={args.rf:.2%})")

    # 8) Salvar saídas
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{args.save_prefix}_{ts}"

    pd.Series(w, name="weight").to_csv(f"{prefix}_weights.csv")
    mu_annual.to_csv(f"{prefix}_mu_annual_lstm.csv")
    vol_annual.to_csv(f"{prefix}_vol_annual_garch.csv")
    Sigma.to_csv(f"{prefix}_cov_annual.csv")

    # 9) Plot: correlação + fronteira (simples)
    corr = rets.corr()
    plt.figure(figsize=(8,6))
    im = plt.imshow(corr, interpolation="nearest")
    plt.title("Matriz de Correlação (histórica)")
    plt.xticks(range(len(tickers)), tickers, rotation=90)
    plt.yticks(range(len(tickers)), tickers)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{prefix}_corr.png", dpi=140)
    plt.close()

    # Fronteira eficiente (amostra) – opcional/rápida
    try:
        fig, ax = plt.subplots(figsize=(7,5))
        plotting.plot_efficient_frontier(ef, ax=ax, show_assets=False)
        ax.set_title("Fronteira Eficiente (amostra)")
        fig.tight_layout()
        fig.savefig(f"{prefix}_ef.png", dpi=140)
        plt.close(fig)
    except Exception:
        pass

    # 10) Dump de resumo
    summary = {
        "tickers": tickers,
        "exp_ret_annual": float(exp_ret),
        "exp_vol_annual": float(exp_vol),
        "sharpe": float(sharpe),
        "rf_annual": float(args.rf),
        "files": {
            "weights_csv": f"{prefix}_weights.csv",
            "mu_lstm_csv": f"{prefix}_mu_annual_lstm.csv",
            "vol_garch_csv": f"{prefix}_vol_annual_garch.csv",
            "cov_annual_csv": f"{prefix}_cov_annual.csv",
            "corr_png": f"{prefix}_corr.png",
            "ef_png": f"{prefix}_ef.png"
        }
    }
    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nArquivos salvos com prefixo: {prefix}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
