"""Aplicação web Flask para treinamento e análise de Redes Neurais."""

from __future__ import annotations

from flask import Flask, render_template, request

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

    form_vals = {
        "modelo": request.form.get("modelo", "perceptron"),
        "base": request.form.get("base", "iris"),
        "ativacao": request.form.get("ativacao", "sigmoide"),
        "taxa_aprendizado": request.form.get("taxa_aprendizado", "0.1"),
        "epocas": request.form.get("epocas", "50"),
        "tamanho_lote": request.form.get("tamanho_lote", "16"),
        "proporcao_teste": request.form.get("proporcao_teste", "0.25"),
        "seed": request.form.get("seed", "42"),
        "camadas_ocultas": request.form.get("camadas_ocultas", "1"),
        "neuronios_oculta": request.form.get("neuronios_oculta", "16"),
        "num_filtros": request.form.get("num_filtros", "4"),
        "tamanho_kernel": request.form.get("tamanho_kernel", "3"),
        "attr1": request.form.get("attr1", "0"),
        "attr2": request.form.get("attr2", "1"),
        "neuronio_idx": request.form.get("neuronio_idx", "0"),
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
            dados = carregar_base(
                nome_base=base_nome,
                proporcao_teste=prop_teste,
                seed=seed,
                arquivo_csv=arquivo_csv,
            )

            if modelo_tipo == "perceptron":
                if dados.tipo == "imagem" and base_nome == "digits":
                    pass  # Digits 8x8 achatado (64 pixels) é aceito pelo Perceptron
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
                        "A CNN requer uma base de imagens (ex.: Dígitos 8x8). "
                        "A base selecionada é tabular."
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

            resultado = {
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
                "img_fronteira": grafico_fronteira_perceptron(
                    res_treino, attr1_idx=attr1, attr2_idx=attr2, neuronio_idx=neuronio_idx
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
        bases=BASES_DISPONIVEIS,
        form=form_vals,
        resultado=resultado,
        erro=erro,
    )


if __name__ == "__main__":
    app.run(debug=True)
