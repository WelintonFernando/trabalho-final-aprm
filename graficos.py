"""Geração de gráficos (Matplotlib -> base64) e tabelas de parâmetros."""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modelos import ResultadoTreino


def _fig_para_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def grafico_perda_acuracia(resultado: ResultadoTreino) -> str:
    epocas = list(range(len(resultado.historico_perda)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epocas, resultado.historico_perda, color="#1F3864", linewidth=2)
    ax1.set_title("Perda por época")
    ax1.set_xlabel("Época (0 = inicial)")
    ax1.set_ylabel("Perda")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(
        epocas,
        [a * 100 for a in resultado.historico_acc_treino],
        label="Treino",
        color="#2E8B57",
        linewidth=2,
    )
    ax2.plot(
        epocas,
        [a * 100 for a in resultado.historico_acc_teste],
        label="Teste",
        color="#C0392B",
        linewidth=2,
        linestyle="--",
    )
    ax2.set_title("Acurácia por época")
    ax2.set_xlabel("Época (0 = inicial)")
    ax2.set_ylabel("Acurácia (%)")
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_matriz_confusao(resultado: ResultadoTreino) -> str:
    mc = resultado.matriz_confusao
    classes = resultado.nomes_classes or [str(i) for i in range(mc.shape[0])]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mc, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title="Matriz de Confusão (Teste)",
        ylabel="Classe Real",
        xlabel="Classe Predita",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    limiar = mc.max() / 2.0 if mc.size else 0.0
    for i in range(mc.shape[0]):
        for j in range(mc.shape[1]):
            cor = "white" if mc[i, j] > limiar else "black"
            ax.text(j, i, f"{mc[i, j]}", ha="center", va="center", color=cor, fontweight="bold")

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_evolucao_parametros(
    resultado: ResultadoTreino,
    neuronio_idx: int = 0,
    max_pesos: int = 6,
) -> str:
    epocas = list(range(len(resultado.historico_W)))
    n_pesos = min(max_pesos, resultado.historico_W[0].shape[0])
    nomes_attr = resultado.nomes_atributos or [f"x{i+1}" for i in range(n_pesos)]

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for j in range(n_pesos):
        serie_w = [W[j, neuronio_idx] for W in resultado.historico_W]
        nome_curto = nomes_attr[j][:22]
        ax.plot(epocas, serie_w, label=f"w[{nome_curto}]", linewidth=1.8)

    serie_b = [b[neuronio_idx] for b in resultado.historico_b]
    ax.plot(epocas, serie_b, label="bias", color="black", linestyle="--", linewidth=2)

    ax.set_title(f"Ajuste dos parâmetros ao longo das épocas (neurônio {neuronio_idx + 1})")
    ax.set_xlabel("Época (0 = valores iniciais)")
    ax.set_ylabel("Valor")
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_norma_variacao(resultado: ResultadoTreino) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for camada, normas in resultado.normas_variacao.items():
        epocas = list(range(1, len(normas) + 1))
        ax.plot(epocas, normas, label=camada, linewidth=2, marker="o", markersize=3)

    ax.set_title("Norma da variação dos pesos por época (||ΔW||)")
    ax.set_xlabel("Época")
    ax.set_ylabel("||W(t) - W(t-1)||")
    ax.legend(loc="best")
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _fig_para_base64(fig)


def grafico_fronteira_perceptron(
    resultado: ResultadoTreino,
    attr1_idx: int = 0,
    attr2_idx: int = 1,
    neuronio_idx: int = 0,
) -> str | None:
    if not resultado.fronteira_info:
        return None

    X_tr = resultado.fronteira_info["X_treino"]
    y_tr = resultado.fronteira_info["y_treino"]
    if X_tr.shape[1] < 2:
        return None

    attr1_idx = max(0, min(attr1_idx, X_tr.shape[1] - 1))
    attr2_idx = max(0, min(attr2_idx, X_tr.shape[1] - 1))
    if attr1_idx == attr2_idx:
        attr2_idx = 1 if attr1_idx == 0 else 0

    nomes_attr = resultado.nomes_atributos or [f"x{i+1}" for i in range(X_tr.shape[1])]
    nomes_classes = resultado.nomes_classes or [str(c) for c in np.unique(y_tr)]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    classes_unicas = np.unique(y_tr)
    cores = plt.cm.tab10(np.linspace(0, 1, max(2, len(classes_unicas))))

    for idx_c, c in enumerate(classes_unicas):
        mascara = y_tr == c
        rotulo = nomes_classes[c] if c < len(nomes_classes) else f"Classe {c}"
        ax.scatter(
            X_tr[mascara, attr1_idx],
            X_tr[mascara, attr2_idx],
            color=cores[idx_c],
            label=rotulo,
            alpha=0.75,
            edgecolors="k",
            linewidths=0.4,
            s=36,
        )

    x1_min, x1_max = X_tr[:, attr1_idx].min() - 0.5, X_tr[:, attr1_idx].max() + 0.5
    x2_min, x2_max = X_tr[:, attr2_idx].min() - 0.5, X_tr[:, attr2_idx].max() + 0.5
    xs = np.linspace(x1_min, x1_max, 200)

    n_ep = len(resultado.historico_W) - 1
    epocas_sel = sorted({0, min(1, n_ep), min(5, n_ep), n_ep})
    estilos = ["dotted", "dashdot", "dashed", "solid"]

    for i, ep in enumerate(epocas_sel):
        W_ep = resultado.historico_W[ep]
        b_ep = resultado.historico_b[ep]
        w1 = W_ep[attr1_idx, neuronio_idx]
        w2 = W_ep[attr2_idx, neuronio_idx]
        b = b_ep[neuronio_idx]

        estilo = estilos[i % len(estilos)]
        cor_linha = "black" if ep == n_ep else "#555555"
        largura = 2.4 if ep == n_ep else 1.4
        rotulo_ep = f"Época {ep}" + (" (final)" if ep == n_ep else "")

        if abs(w2) > 1e-8:
            ys = -(w1 * xs + b) / w2
            ax.plot(xs, ys, linestyle=estilo, color=cor_linha, linewidth=largura, label=rotulo_ep)
        elif abs(w1) > 1e-8:
            x_vert = -b / w1
            ax.axvline(x_vert, linestyle=estilo, color=cor_linha, linewidth=largura, label=rotulo_ep)

    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)
    ax.set_title(f"Fronteira de Decisão — Neurônio {neuronio_idx + 1}")
    ax.set_xlabel(f"{nomes_attr[attr1_idx]} (padronizado)")
    ax.set_ylabel(f"{nomes_attr[attr2_idx]} (padronizado)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _fig_para_base64(fig)


def montar_tabela_parametros(
    resultado: ResultadoTreino,
    neuronio_idx: int = 0,
    max_pesos: int = 6,
) -> dict:
    """Monta cabeçalho e linhas da tabela de evolução de bias e primeiros pesos."""
    n_ep = len(resultado.historico_W) - 1
    n_pesos = min(max_pesos, resultado.historico_W[0].shape[0])

    epocas_sel = sorted({0, min(1, n_ep), min(2, n_ep), min(5, n_ep), max(0, n_ep // 2), n_ep})
    colunas = ["Época", "bias"] + [f"w{j+1}" for j in range(n_pesos)]

    linhas = []
    for ep in epocas_sel:
        b_val = float(resultado.historico_b[ep][neuronio_idx])
        ws = [float(resultado.historico_W[ep][j, neuronio_idx]) for j in range(n_pesos)]
        linhas.append([str(ep), f"{b_val:+.4f}"] + [f"{w:+.4f}" for w in ws])

    # Linha de variação total (Delta = final - inicial)
    b_ini = float(resultado.historico_b[0][neuronio_idx])
    b_fim = float(resultado.historico_b[-1][neuronio_idx])
    deltas_w = [
        float(resultado.historico_W[-1][j, neuronio_idx] - resultado.historico_W[0][j, neuronio_idx])
        for j in range(n_pesos)
    ]
    linhas.append(["Δ total", f"{(b_fim - b_ini):+.4f}"] + [f"{dw:+.4f}" for dw in deltas_w])

    return {"colunas": colunas, "linhas": linhas}


def grafico_mapa_calor_pesos(resultado: ResultadoTreino) -> str | None:
    """Mapa de calor dos pesos (inicial x final) da 1ª camada do MLP."""
    if resultado.pesos_iniciais is None or resultado.pesos_finais is None:
        return None
    if resultado.pesos_iniciais.ndim != 2:
        return None

    W_ini = resultado.pesos_iniciais
    W_fim = resultado.pesos_finais
    vmax = float(max(np.abs(W_ini).max(), np.abs(W_fim).max(), 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    im1 = ax1.imshow(W_ini, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.set_title("Pesos Iniciais (Época 0)")
    ax1.set_xlabel("Neurônio (1ª camada)")
    ax1.set_ylabel("Atributo de entrada")

    im2 = ax2.imshow(W_fim, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax2.set_title("Pesos Finais (Última época)")
    ax2.set_xlabel("Neurônio (1ª camada)")
    ax2.set_ylabel("Atributo de entrada")

    fig.colorbar(im2, ax=[ax1, ax2], fraction=0.03, pad=0.04, label="Valor do peso")
    fig.suptitle("Mapa de Calor dos Pesos — Inicial × Final", fontsize=12, fontweight="bold")
    return _fig_para_base64(fig)


def grafico_filtros_cnn(resultado: ResultadoTreino) -> str | None:
    """Visualização dos filtros (kernels) da CNN antes e depois do treinamento."""
    if resultado.pesos_iniciais is None or resultado.pesos_finais is None:
        return None
    if resultado.pesos_iniciais.ndim != 3:
        return None

    k_ini = resultado.pesos_iniciais
    k_fim = resultado.pesos_finais
    n_filtros = min(k_ini.shape[0], 12)
    vmax = float(max(np.abs(k_ini[:n_filtros]).max(), np.abs(k_fim[:n_filtros]).max(), 1e-6))

    fig, axes = plt.subplots(2, n_filtros, figsize=(max(6.5, n_filtros * 1.9), 4.2))
    if n_filtros == 1:
        axes = axes.reshape(2, 1)

    for i in range(n_filtros):
        im = axes[0, i].imshow(k_ini[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, i].set_title(f"Filtro {i + 1}\n(Inicial)", fontsize=9)
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])

        axes[1, i].imshow(k_fim[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1, i].set_title(f"Filtro {i + 1}\n(Final)", fontsize=9)
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03, label="Peso")
    fig.suptitle("Filtros (Kernels) da CNN — Antes e Depois do Treinamento", fontsize=12, fontweight="bold")
    return _fig_para_base64(fig)
