"""Carregamento, validação e pré-processamento das bases de dados."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


class ErroDados(ValueError):
    """Erro de validação ou carregamento de dados para exibição amigável na UI."""


@dataclass
class ConjuntoDados:
    nome: str
    tipo: str  # "tabular" ou "imagem"
    X_treino: np.ndarray
    X_teste: np.ndarray
    y_treino: np.ndarray
    y_teste: np.ndarray
    nomes_atributos: list[str]
    nomes_classes: list[str]
    n_classes: int
    formato_imagem: tuple[int, int] | None = None
    media_treino: np.ndarray | None = None
    desvio_treino: np.ndarray | None = None


BASES_DISPONIVEIS = {
    "iris": "Iris (tabular, 3 classes)",
    "breast_cancer": "Câncer de Mama / Breast Cancer (tabular, 2 classes)",
    "digits": "Dígitos 8x8 / load_digits (imagem, 10 classes)",
    "csv": "Base CSV exclusiva (upload)",
}


def _ler_csv_upload(arquivo_csv) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Lê e valida um arquivo CSV enviado via formulário Flask."""
    if arquivo_csv is None or not getattr(arquivo_csv, "filename", ""):
        raise ErroDados("Selecione um arquivo CSV válido antes de treinar.")

    nome_arquivo = arquivo_csv.filename.lower()
    if not nome_arquivo.endswith(".csv"):
        raise ErroDados("O arquivo enviado deve ter extensão .csv.")

    conteudo_bytes = arquivo_csv.read()
    if not conteudo_bytes:
        raise ErroDados("O arquivo CSV enviado está vazio.")

    try:
        texto = conteudo_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = conteudo_bytes.decode("latin-1", errors="replace")

    primeira_linha = texto.splitlines()[0] if texto.splitlines() else ""
    separador = ";" if primeira_linha.count(";") > primeira_linha.count(",") else ","

    try:
        df = pd.read_csv(io.StringIO(texto), sep=separador)
    except Exception as exc:
        raise ErroDados(f"Não foi possível ler o CSV: {exc}") from exc

    if df.shape[1] < 2:
        raise ErroDados(
            "O CSV deve ter pelo menos 2 colunas (atributos numéricos e última coluna como classe)."
        )
    if df.shape[0] < 10:
        raise ErroDados("O CSV deve conter pelo menos 10 registros para treino e teste.")

    if df.isna().any().any():
        cols_nulas = [col for col in df.columns if df[col].isna().any()]
        raise ErroDados(
            "O CSV contém valores ausentes nas colunas: "
            f"{', '.join(map(str, cols_nulas))}. Trate os nulos antes do upload."
        )

    colunas_atributos = list(df.columns[:-1])
    coluna_classe = df.columns[-1]

    colunas_nao_numericas = [
        str(col)
        for col in colunas_atributos
        if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if colunas_nao_numericas:
        raise ErroDados(
            "Todos os atributos do CSV devem ser numéricos. Colunas não numéricas encontradas: "
            f"{', '.join(colunas_nao_numericas)}."
        )

    X = df[colunas_atributos].to_numpy(dtype=float)
    y_bruto = df[coluna_classe].to_numpy()

    codificador = LabelEncoder()
    y = codificador.fit_transform(y_bruto)
    nomes_classes = [str(c) for c in codificador.classes_]

    if len(nomes_classes) < 2:
        raise ErroDados("A última coluna (classe) deve possuir pelo menos 2 classes distintas.")

    return X, y, [str(c) for c in colunas_atributos], nomes_classes


def carregar_base(
    nome_base: str,
    proporcao_teste: float = 0.25,
    seed: int = 42,
    arquivo_csv=None,
) -> ConjuntoDados:
    """Carrega a base escolhida, faz a divisão treino/teste e aplica o pré-processamento."""
    if not (0.05 <= proporcao_teste <= 0.5):
        raise ErroDados("A proporção de teste deve ficar entre 5% e 50% (0,05 a 0,50).")

    if nome_base == "iris":
        dados = load_iris()
        X = dados.data.astype(float)
        y = dados.target.astype(int)
        nomes_atributos = list(dados.feature_names)
        nomes_classes = [str(c) for c in dados.target_names]
        tipo = "tabular"
        formato_imagem = None
        titulo = "Iris"
    elif nome_base == "breast_cancer":
        dados = load_breast_cancer()
        X = dados.data.astype(float)
        y = dados.target.astype(int)
        nomes_atributos = list(dados.feature_names)
        nomes_classes = [str(c) for c in dados.target_names]
        tipo = "tabular"
        formato_imagem = None
        titulo = "Câncer de Mama (Breast Cancer)"
    elif nome_base == "digits":
        dados = load_digits()
        # Escala pixels de [0, 16] para [0, 1] conforme RF5
        X = (dados.data / 16.0).astype(float)
        y = dados.target.astype(int)
        nomes_atributos = [f"pixel_{i}" for i in range(X.shape[1])]
        nomes_classes = [str(c) for c in dados.target_names]
        tipo = "imagem"
        formato_imagem = (8, 8)
        titulo = "Dígitos 8x8 (load_digits)"
    elif nome_base == "csv":
        X, y, nomes_atributos, nomes_classes = _ler_csv_upload(arquivo_csv)
        tipo = "tabular"
        formato_imagem = None
        titulo = f"CSV ({arquivo_csv.filename})"
    else:
        raise ErroDados(f"Base de dados desconhecida: '{nome_base}'.")

    # Divisão estratificada quando todas as classes têm >= 2 amostras
    _, contagens = np.unique(y, return_counts=True)
    stratify = y if np.all(contagens >= 2) else None

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X,
        y,
        test_size=proporcao_teste,
        random_state=seed,
        stratify=stratify,
    )

    media_treino = None
    desvio_treino = None

    if tipo == "tabular":
        # Padronização ajustada APENAS no treino para evitar vazamento de dados (RF5)
        scaler = StandardScaler()
        X_treino = scaler.fit_transform(X_treino)
        X_teste = scaler.transform(X_teste)
        media_treino = scaler.mean_
        desvio_treino = scaler.scale_

    return ConjuntoDados(
        nome=titulo,
        tipo=tipo,
        X_treino=X_treino,
        X_teste=X_teste,
        y_treino=y_treino,
        y_teste=y_teste,
        nomes_atributos=nomes_atributos,
        nomes_classes=nomes_classes,
        n_classes=len(nomes_classes),
        formato_imagem=formato_imagem,
        media_treino=media_treino,
        desvio_treino=desvio_treino,
    )
