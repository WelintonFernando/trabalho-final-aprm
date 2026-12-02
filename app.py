"""Aplicação web Flask para treinamento e análise de Redes Neurais."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris

from dados import BASES_DISPONIVEIS, ErroDados, carregar_base
from graficos import (
    grafico_evolucao_parametros,
    grafico_filtros_cnn,
    grafico_fronteira_perceptron,
    grafico_mapa_calor_pesos,
    grafico_matriz_confusao,
    grafico_norma_variacao,
    grafico_perda_acuracia,
    montar_tabela_parametros,
)
from modelos import CNNTorch, ErroModelo, MLPTorch, PerceptronNumPy

app = Flask(__name__)

_CSV_CACHE_DIR = Path(tempfile.gettempdir()) / "aprm_csv_cache"
_MODELOS_TREINADOS: dict[str, dict] = {}
_MAX_MODELOS_CACHE = 12


def _registrar_modelo_treinado(
    modelo_tipo: str,
    modelo_obj,
    dados,
) -> str:
    if len(_MODELOS_TREINADOS) >= _MAX_MODELOS_CACHE:
        mais_antigo = next(iter(_MODELOS_TREINADOS))
        _MODELOS_TREINADOS.pop(mais_antigo, None)
    token = uuid4().hex
    _MODELOS_TREINADOS[token] = {
        "modelo_tipo": modelo_tipo,
        "modelo": modelo_obj,
        "tipo_dados": dados.tipo,
        "media_treino": dados.media_treino,
        "desvio_treino": dados.desvio_treino,
        "nomes_atributos": dados.nomes_atributos,
        "nomes_classes": dados.nomes_classes,
        "formato_imagem": dados.formato_imagem,
    }
    return token


class _ArquivoCSVEmCache:
    """Wrapper leve para reutilizar um CSV já enviado entre submissões."""

    def __init__(self, filename: str, conteudo: bytes):
        self.filename = filename
        self._conteudo = conteudo

    def read(self) -> bytes:
        return self._conteudo


def _salvar_csv_cache(filename: str, conteudo: bytes) -> str:
    _CSV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    (_CSV_CACHE_DIR / f"{token}.csv").write_bytes(conteudo)
    (_CSV_CACHE_DIR / f"{token}.name").write_text(filename, encoding="utf-8")
    return token


def _carregar_csv_cache(token: str) -> _ArquivoCSVEmCache | None:
    if not token or len(token) != 32 or not token.isalnum():
        return None
    caminho_csv = _CSV_CACHE_DIR / f"{token}.csv"
    caminho_nome = _CSV_CACHE_DIR / f"{token}.name"
    if not caminho_csv.is_file() or not caminho_nome.is_file():
        return None
    nome = caminho_nome.read_text(encoding="utf-8").strip()
    return _ArquivoCSVEmCache(nome, caminho_csv.read_bytes())

ATRIBUTOS_BASES = {
    "iris": list(load_iris().feature_names),
    "breast_cancer": list(load_breast_cancer().feature_names),
    "digits": [f"pixel_{i} (8×8)" for i in range(64)],
}

PARAMETROS_AJUDA = {
    "modelo": {
        "titulo": "Modelo de Rede Neural",
        "texto": "Escolhe a arquitetura treinada: Perceptron (1 camada em NumPy, separação linear), MLP (múltiplas camadas densas para padrões não lineares) ou CNN (convolução 2D para imagens).",
    },
    "base": {
        "titulo": "Base de Dados",
        "texto": "Define o conjunto de entrada. Bases tabulares (Iris, Câncer de Mama e CSV exclusivo) funcionam com Perceptron e MLP; Dígitos 8×8 é uma base de imagens e permite também treinar a CNN.",
    },
    "arquivo_csv": {
        "titulo": "Arquivo CSV Exclusivo",
        "texto": "Envie seu arquivo .csv quando selecionar a opção CSV. Todas as colunas de atributos devem ser numéricas (sem nulos) e a última coluna deve conter a classe alvo.",
    },
    "ativacao": {
        "titulo": "Função de Ativação",
        "texto": "Transforma a soma ponderada z do neurônio. Degrau produz 0 ou 1 (apenas Perceptron). Sigmoide e tanh produzem saídas suaves. ReLU e Leaky ReLU aceleram o aprendizado por gradiente em MLP e CNN.",
    },
    "taxa_aprendizado": {
        "titulo": "Taxa de Aprendizado (η)",
        "texto": "Controla o tamanho do passo de ajuste dos pesos a cada atualização. Valores muito baixos (ex.: 0,001) deixam o treino lento; valores altos (ex.: 1,0) podem causar oscilações na perda.",
    },
    "epocas": {
        "titulo": "Número de Épocas",
        "texto": "Quantas passagens completas pelo conjunto de treino serão feitas. Mais épocas permitem maior ajuste, mas podem causar sobreajuste. Limite: até 200 (Perceptron/MLP) ou até 30 (CNN).",
    },
    "tamanho_lote": {
        "titulo": "Tamanho do Lote (Batch)",
        "texto": "Quantidade de amostras usadas antes de atualizar os pesos. Lote igual a 1 atualiza amostra por amostra (útil para conferir o cálculo manual); lotes maiores estabilizam o gradiente.",
    },
    "proporcao_teste": {
        "titulo": "Proporção de Teste",
        "texto": "Fração dos dados separada para avaliar a generalização após o treino (ex.: 0,25 separa 25% para teste e 75% para treino). A padronização é calculada apenas no treino.",
    },
    "seed": {
        "titulo": "Semente Aleatória (Seed)",
        "texto": "Número fixo que garante reprodutibilidade na divisão treino/teste, no embaralhamento dos lotes e nos pesos iniciais. Com a mesma semente, os resultados se repetem.",
    },
    "camadas_ocultas": {
        "titulo": "Camadas Ocultas (MLP)",
        "texto": "Quantidade de camadas intermediárias entre a entrada e a saída (1 a 5). Mais camadas permitem aprender fronteiras mais complexas, porém exigem mais cuidado com taxa e épocas.",
    },
    "neuronios_oculta": {
        "titulo": "Neurônios por Camada (MLP)",
        "texto": "Quantos neurônios existem em cada camada oculta (2 a 256). Mais neurônios aumentam a capacidade do modelo, mas também o risco de memorizar ruídos do treino.",
    },
    "num_filtros": {
        "titulo": "Número de Filtros (CNN)",
        "texto": "Quantidade de kernels independentes aprendidos pela camada convolucional (2 a 32). Cada filtro se especializa em detectar um padrão local diferente, como bordas ou traços.",
    },
    "tamanho_kernel": {
        "titulo": "Tamanho do Kernel (CNN)",
        "texto": "Dimensão espacial k×k da janela que desliza sobre a imagem (2 a 5). Kernels 3×3 capturam bem traços locais com poucos parâmetros.",
    },
    "neuronio_idx": {
        "titulo": "Índice do Neurônio / Filtro",
        "texto": "Seleciona qual neurônio (ou qual filtro, na CNN) terá seu bias e primeiros pesos exibidos na tabela época a época e no gráfico de trajetória (índice 0 é o primeiro).",
    },
    "attr1": {
        "titulo": "Atributo X da Fronteira (Perceptron)",
        "texto": "Índice da coluna usada no eixo horizontal (X) para desenhar as retas de fronteira de decisão do Perceptron em épocas selecionadas.",
    },
    "attr2": {
        "titulo": "Atributo Y da Fronteira (Perceptron)",
        "texto": "Índice da coluna usada no eixo vertical (Y) para desenhar as retas de fronteira de decisão do Perceptron junto com o Atributo X.",
    },
}


def _parse_float(valor: str, nome: str) -> float:
    try:
        return float(valor.replace(",", "."))
    except ValueError as exc:
        raise ErroModelo(f"Valor inválido para '{nome}': '{valor}'.") from exc


def _parse_int(valor: str, nome: str) -> int:
    try:
        return int(valor)
    except ValueError as exc:
        raise ErroModelo(f"Valor inteiro inválido para '{nome}': '{valor}'.") from exc


@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    erro = None

    modelo_query = request.args.get("modelo", "perceptron")
    if modelo_query not in ("perceptron", "mlp", "cnn"):
        modelo_query = "perceptron"

    padrao_base = "digits" if modelo_query == "cnn" else "iris"
    padrao_ativ = "relu" if modelo_query in ("mlp", "cnn") else "sigmoide"
    padrao_epocas = "15" if modelo_query == "cnn" else "50"
    padrao_lote = "32" if modelo_query == "cnn" else "16"

    form_vals = {
        "modelo": request.form.get("modelo", modelo_query),
        "base": request.form.get("base", padrao_base),
        "ativacao": request.form.get("ativacao", padrao_ativ),
        "taxa_aprendizado": request.form.get("taxa_aprendizado", "0.1"),
        "epocas": request.form.get("epocas", padrao_epocas),
        "tamanho_lote": request.form.get("tamanho_lote", padrao_lote),
        "proporcao_teste": request.form.get("proporcao_teste", "0.25"),
        "seed": request.form.get("seed", "42"),
        "camadas_ocultas": request.form.get("camadas_ocultas", "1"),
        "neuronios_oculta": request.form.get("neuronios_oculta", "16"),
        "num_filtros": request.form.get("num_filtros", "4"),
        "tamanho_kernel": request.form.get("tamanho_kernel", "3"),
        "attr1": request.form.get("attr1", "0"),
        "attr2": request.form.get("attr2", "1"),
        "neuronio_idx": request.form.get("neuronio_idx", "0"),
        "csv_token": request.form.get("csv_token", "").strip(),
        "csv_nome": request.form.get("csv_nome", "").strip(),
    }

    if request.method == "POST":
        try:
            modelo_tipo = form_vals["modelo"]
            base_nome = form_vals["base"]
            ativacao = form_vals["ativacao"]

            taxa = _parse_float(form_vals["taxa_aprendizado"], "Taxa de aprendizado")
            epocas = _parse_int(form_vals["epocas"], "Épocas")
            lote = _parse_int(form_vals["tamanho_lote"], "Tamanho do lote")
            prop_teste = _parse_float(form_vals["proporcao_teste"], "Proporção de teste")
            seed = _parse_int(form_vals["seed"], "Semente aleatória")
            attr1 = _parse_int(form_vals["attr1"], "Atributo 1 (Fronteira)")
            attr2 = _parse_int(form_vals["attr2"], "Atributo 2 (Fronteira)")
            neuronio_idx = _parse_int(form_vals["neuronio_idx"], "Neurônio analisado")

            arquivo_csv = request.files.get("arquivo_csv")
            if arquivo_csv is not None and getattr(arquivo_csv, "filename", ""):
                raw_bytes = arquivo_csv.read()
                if raw_bytes:
                    token = _salvar_csv_cache(arquivo_csv.filename, raw_bytes)
                    form_vals["csv_token"] = token
                    form_vals["csv_nome"] = arquivo_csv.filename
                    arquivo_csv = _ArquivoCSVEmCache(arquivo_csv.filename, raw_bytes)
                else:
                    arquivo_csv = _ArquivoCSVEmCache(arquivo_csv.filename, b"")
            elif form_vals["csv_token"]:
                csv_cache = _carregar_csv_cache(form_vals["csv_token"])
                if csv_cache is not None:
                    arquivo_csv = csv_cache
                    form_vals["csv_nome"] = csv_cache.filename

            dados = carregar_base(
                nome_base=base_nome,
                proporcao_teste=prop_teste,
                seed=seed,
                arquivo_csv=arquivo_csv,
            )

            if modelo_tipo == "perceptron":
                modelo = PerceptronNumPy(
                    n_entradas=dados.X_treino.shape[1],
                    n_classes=dados.n_classes,
                    ativacao=ativacao,
                    taxa_aprendizado=taxa,
                    epocas=epocas,
                    tamanho_lote=lote,
                    seed=seed,
                )
                res_treino = modelo.treinar(dados)
            elif modelo_tipo == "mlp":
                camadas_ocultas = _parse_int(form_vals["camadas_ocultas"], "Camadas ocultas")
                neuronios_oculta = _parse_int(
                    form_vals["neuronios_oculta"], "Neurônios por camada oculta"
                )
                modelo = MLPTorch(
                    n_entradas=dados.X_treino.shape[1],
                    n_classes=dados.n_classes,
                    camadas_ocultas=camadas_ocultas,
                    neuronios_oculta=neuronios_oculta,
                    ativacao=ativacao,
                    taxa_aprendizado=taxa,
                    epocas=epocas,
                    tamanho_lote=lote,
                    seed=seed,
                )
                res_treino = modelo.treinar(dados)
            elif modelo_tipo == "cnn":
                if dados.tipo != "imagem" or dados.formato_imagem is None:
                    raise ErroModelo(
                        "A CNN requer uma base de imagens (selecione 'Dígitos 8x8 / load_digits'). "
                        "A base selecionada atualmente é tabular."
                    )
                num_filtros = _parse_int(form_vals["num_filtros"], "Número de filtros")
                tamanho_kernel = _parse_int(form_vals["tamanho_kernel"], "Tamanho do kernel")
                modelo = CNNTorch(
                    formato_imagem=dados.formato_imagem,
                    n_classes=dados.n_classes,
                    num_filtros=num_filtros,
                    tamanho_kernel=tamanho_kernel,
                    ativacao=ativacao,
                    taxa_aprendizado=taxa,
                    epocas=epocas,
                    tamanho_lote=lote,
                    seed=seed,
                )
                res_treino = modelo.treinar(dados)
            else:
                raise ErroModelo(f"Modelo inválido: '{modelo_tipo}'.")

            n_neuronios = res_treino.historico_W[0].shape[1]
            neuronio_idx = max(0, min(neuronio_idx, n_neuronios - 1))
            modelo_token = _registrar_modelo_treinado(modelo_tipo, modelo, dados)
            valores_padrao = (
                [round(float(v), 4) for v in dados.media_treino]
                if dados.media_treino is not None
                else [0.0] * dados.X_treino.shape[1]
            )

            resultado = {
                "modelo_token": modelo_token,
                "modelo_tipo": modelo_tipo,
                "tipo_dados": dados.tipo,
                "formato_imagem": list(dados.formato_imagem) if dados.formato_imagem else None,
                "valores_padrao_registro": valores_padrao,
                "nomes_classes": dados.nomes_classes,
                "modelo": res_treino.modelo_nome,
                "base": dados.nome,
                "ativacao": res_treino.ativacao,
                "n_treino": len(dados.y_treino),
                "n_teste": len(dados.y_teste),
                "n_atributos": dados.X_treino.shape[1],
                "n_classes": dados.n_classes,
                "n_neuronios": n_neuronios,
                "neuronio_idx": neuronio_idx,
                "nomes_atributos": dados.nomes_atributos,
                "acuracia_treino": f"{res_treino.acuracia_treino * 100:.1f}%",
                "acuracia_teste": f"{res_treino.acuracia_teste * 100:.1f}%",
                "perda_final": f"{res_treino.perda_final:.4f}",
                "tabela_parametros": montar_tabela_parametros(res_treino, neuronio_idx=neuronio_idx),
                "img_perda_acc": grafico_perda_acuracia(res_treino),
                "img_confusao": grafico_matriz_confusao(res_treino),
                "img_evolucao": grafico_evolucao_parametros(res_treino, neuronio_idx=neuronio_idx),
                "img_norma": grafico_norma_variacao(res_treino),
                "img_fronteira": (
                    grafico_fronteira_perceptron(
                        res_treino, attr1_idx=attr1, attr2_idx=attr2, neuronio_idx=neuronio_idx
                    )
                    if modelo_tipo == "perceptron"
                    else None
                ),
                "img_mapa_calor": (
                    grafico_mapa_calor_pesos(res_treino) if modelo_tipo == "mlp" else None
                ),
                "img_filtros_cnn": (
                    grafico_filtros_cnn(res_treino) if modelo_tipo == "cnn" else None
                ),
            }

        except (ErroDados, ErroModelo) as exc:
            erro = str(exc)
        except Exception as exc:
            erro = f"Erro inesperado ao executar o treinamento: {exc}"

    return render_template(
        "index.html",
        pagina_ativa="treinador",
        modelo_selecionado=form_vals["modelo"],
        bases=BASES_DISPONIVEIS,
        atributos_bases=ATRIBUTOS_BASES,
        ajuda=PARAMETROS_AJUDA,
        form=form_vals,
        resultado=resultado,
        erro=erro,
    )


@app.route("/prever_registro", methods=["POST"])
def prever_registro():
    payload = request.get_json(silent=True) or {}
    token = str(payload.get("modelo_token", "")).strip()
    entry = _MODELOS_TREINADOS.get(token)
    if not entry:
        return (
            jsonify({"erro": "Modelo não encontrado ou sessão expirada. Treine o modelo novamente."}),
            400,
        )
    if entry["tipo_dados"] != "tabular":
        return jsonify({"erro": "A edição de registro em tabela está disponível apenas para bases tabulares."}), 400

    linhas_raw = payload.get("linhas")
    if not isinstance(linhas_raw, list) or not linhas_raw:
        return jsonify({"erro": "Envie pelo menos uma linha válida para previsão."}), 400

    n_cols = len(entry["nomes_atributos"])
    linhas_num = []
    for idx_linha, linha in enumerate(linhas_raw):
        if not isinstance(linha, list) or len(linha) != n_cols:
            return (
                jsonify({"erro": f"A linha {idx_linha + 1} deve conter exatamente {n_cols} colunas."}),
                400,
            )
        valores = []
        for idx_col, val in enumerate(linha):
            try:
                num = float(str(val).strip().replace(",", "."))
                if not np.isfinite(num):
                    raise ValueError
                valores.append(num)
            except ValueError:
                col_nome = entry["nomes_atributos"][idx_col]
                return (
                    jsonify({"erro": f"Valor inválido na linha {idx_linha + 1}, coluna '{col_nome}'."}),
                    400,
                )
        linhas_num.append(valores)

    X_bruto = np.array(linhas_num, dtype=float)
    media = entry["media_treino"]
    desvio = entry["desvio_treino"]
    if media is not None and desvio is not None:
        escala = np.where(desvio == 0.0, 1.0, desvio)
        X_proc = (X_bruto - media) / escala
    else:
        X_proc = X_bruto

    classes_idx, probs = entry["modelo"].prever_detalhado(X_proc)
    nomes_classes = entry["nomes_classes"]

    resultados = []
    for i in range(len(X_proc)):
        c_idx = int(classes_idx[i])
        p_lista = [
            {"classe": nomes_classes[j], "pct": round(float(probs[i, j]) * 100.0, 1)}
            for j in range(len(nomes_classes))
        ]
        p_lista.sort(key=lambda item: item["pct"], reverse=True)
        resultados.append(
            {
                "classe": nomes_classes[c_idx],
                "classe_idx": c_idx,
                "probabilidades": p_lista,
            }
        )

    return jsonify({"resultados": resultados})


@app.route("/prever_desenho", methods=["POST"])
def prever_desenho():
    payload = request.get_json(silent=True) or {}
    token = str(payload.get("modelo_token", "")).strip()
    entry = _MODELOS_TREINADOS.get(token)
    if not entry:
        return (
            jsonify({"erro": "Modelo não encontrado ou sessão expirada. Treine a CNN novamente."}),
            400,
        )
    if entry["modelo_tipo"] != "cnn" or not entry["formato_imagem"]:
        return jsonify({"erro": "O quadro de desenho funciona apenas com a CNN treinada em imagens."}), 400

    h, w = entry["formato_imagem"]
    matriz = payload.get("matriz")
    if not isinstance(matriz, list) or len(matriz) != h * w:
        return jsonify({"erro": f"A matriz enviada deve conter {h * w} valores ({h}x{w})."}), 400

    try:
        arr = np.array([float(v) for v in matriz], dtype=float)
    except (TypeError, ValueError):
        return jsonify({"erro": "A matriz contém valores inválidos."}), 400

    arr = np.clip(arr, 0.0, 1.0).reshape(1, -1)
    classes_idx, probs = entry["modelo"].prever_detalhado(arr)
    nomes_classes = entry["nomes_classes"]

    c_idx = int(classes_idx[0])
    p_lista = [
        {"classe": nomes_classes[j], "pct": round(float(probs[0, j]) * 100.0, 1)}
        for j in range(len(nomes_classes))
    ]
    p_lista.sort(key=lambda item: item["pct"], reverse=True)

    return jsonify(
        {
            "classe": nomes_classes[c_idx],
            "classe_idx": c_idx,
            "probabilidades": p_lista,
        }
    )


@app.route("/modelo/<nome_modelo>")
def explicacao_modelo(nome_modelo: str):
    if nome_modelo not in ("perceptron", "mlp", "cnn"):
        abort(404)
    return render_template(
        "explicacao_modelo.html",
        pagina_ativa=f"guia-{nome_modelo}",
        modelo_ativo=nome_modelo,
        modelo_selecionado=None,
    )


if __name__ == "__main__":
    app.run(debug=True)
