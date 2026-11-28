"""Modelos de redes neurais e registro do histórico de pesos e bias."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix

from dados import ConjuntoDados


class ErroModelo(ValueError):
    """Erro de configuração ou incompatibilidade de modelo/ativação."""


@dataclass
class ResultadoTreino:
    modelo_nome: str
    ativacao: str
    acuracia_treino: float
    acuracia_teste: float
    perda_final: float
    matriz_confusao: np.ndarray
    historico_perda: list[float]
    historico_acc_treino: list[float]
    historico_acc_teste: list[float]
    # Histórico da camada analisada (época 0 até N): lista de arrays (n_in, n_out) e (n_out,)
    historico_W: list[np.ndarray]
    historico_b: list[np.ndarray]
    # Norma da variação dos pesos por época (época 1 até N) por camada
    normas_variacao: dict[str, list[float]]
    # Pesos completos inicial/final para mapas de calor (MLP) ou filtros (CNN)
    pesos_iniciais: np.ndarray | None = None
    pesos_finais: np.ndarray | None = None
    nomes_atributos: list[str] | None = None
    nomes_classes: list[str] | None = None
    # Dados específicos para fronteira de decisão do Perceptron
    fronteira_info: dict | None = None


def _sigmoide(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class PerceptronNumPy:
    """Perceptron de camada única implementado do zero em NumPy."""

    ATIVACOES_PERMITIDAS = {"degrau", "sigmoide", "tanh"}

    def __init__(
        self,
        n_entradas: int,
        n_classes: int,
        ativacao: str = "sigmoide",
        taxa_aprendizado: float = 0.1,
        epocas: int = 50,
        tamanho_lote: int = 16,
        seed: int = 42,
    ):
        if ativacao not in self.ATIVACOES_PERMITIDAS:
            raise ErroModelo(
                f"Ativação '{ativacao}' não é permitida para o Perceptron. "
                "Escolha entre: degrau, sigmoide ou tanh."
            )
        if not (0.0001 <= taxa_aprendizado <= 10.0):
            raise ErroModelo("A taxa de aprendizado deve estar entre 0,0001 e 10,0.")
        if not (1 <= epocas <= 200):
            raise ErroModelo("O número de épocas para o Perceptron deve estar entre 1 e 200.")
        if tamanho_lote < 1:
            raise ErroModelo("O tamanho do lote deve ser pelo menos 1.")

        self.n_entradas = n_entradas
        self.n_classes = n_classes
        self.n_saidas = 1 if n_classes == 2 else n_classes
        self.ativacao = ativacao
        self.taxa = taxa_aprendizado
        self.epocas = epocas
        self.tamanho_lote = tamanho_lote
        self.seed = seed

        rng = np.random.default_rng(seed)
        # Inicialização pequena e reprodutível (mesmo espírito da apostila)
        self.W = rng.normal(loc=0.0, scale=0.3, size=(n_entradas, self.n_saidas))
        self.b = np.zeros(self.n_saidas, dtype=float)

    def _ativar(self, z: np.ndarray) -> np.ndarray:
        if self.ativacao == "degrau":
            return np.where(z >= 0.0, 1.0, 0.0)
        if self.ativacao == "sigmoide":
            return _sigmoide(z)
        return np.tanh(z)

    def _preparar_alvos(self, y: np.ndarray) -> np.ndarray:
        if self.n_saidas == 1:
            t = y.reshape(-1, 1).astype(float)
            if self.ativacao == "tanh":
                t = np.where(t == 1.0, 1.0, -1.0)
            return t

        t = np.zeros((len(y), self.n_saidas), dtype=float)
        t[np.arange(len(y)), y] = 1.0
        if self.ativacao == "tanh":
            t = np.where(t == 1.0, 1.0, -1.0)
        return t

    def forward(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.W + self.b
        return self._ativar(z)

    def prever(self, X: np.ndarray) -> np.ndarray:
        saida = self.forward(X)
        if self.n_saidas == 1:
            limiar = 0.0 if self.ativacao == "tanh" else 0.5
            return (saida.ravel() >= limiar).astype(int)
        return np.argmax(saida, axis=1)

    def _calcular_perda(self, X: np.ndarray, T: np.ndarray) -> float:
        y_hat = self.forward(X)
        # Erro quadrático médio (MSE / 2) consistente com a regra delta
        return float(0.5 * np.mean((T - y_hat) ** 2))

    def treinar(self, dados: ConjuntoDados) -> ResultadoTreino:
        X_tr, y_tr = dados.X_treino, dados.y_treino
        X_te, y_te = dados.X_teste, dados.y_teste
        T_tr = self._preparar_alvos(y_tr)

        rng = np.random.default_rng(self.seed)
        n_amostras = len(X_tr)

        historico_W = [self.W.copy()]
        historico_b = [self.b.copy()]
        historico_perda = [self._calcular_perda(X_tr, T_tr)]
        historico_acc_tr = [float(np.mean(self.prever(X_tr) == y_tr))]
        historico_acc_te = [float(np.mean(self.prever(X_te) == y_te))]
        normas_camada: list[float] = []

        for _ in range(self.epocas):
            W_antes = self.W.copy()
            indices = rng.permutation(n_amostras)

            for inicio in range(0, n_amostras, self.tamanho_lote):
                lote_idx = indices[inicio : inicio + self.tamanho_lote]
                X_lote = X_tr[lote_idx]
                T_lote = T_tr[lote_idx]

                y_hat = self.forward(X_lote)
                erro = T_lote - y_hat

                if self.ativacao == "degrau":
                    # Regra clássica do Perceptron: w <- w + eta * (t - y) * x
                    fator = erro
                elif self.ativacao == "sigmoide":
                    # Regra delta com derivada da sigmoide: y * (1 - y)
                    fator = erro * y_hat * (1.0 - y_hat)
                else:
                    # Regra delta com derivada da tanh: 1 - y^2
                    fator = erro * (1.0 - y_hat ** 2)

                m = len(X_lote)
                self.W += self.taxa * (X_lote.T @ fator) / m
                self.b += self.taxa * np.mean(fator, axis=0)

            historico_W.append(self.W.copy())
            historico_b.append(self.b.copy())
            historico_perda.append(self._calcular_perda(X_tr, T_tr))
            historico_acc_tr.append(float(np.mean(self.prever(X_tr) == y_tr)))
            historico_acc_te.append(float(np.mean(self.prever(X_te) == y_te)))
            normas_camada.append(float(np.linalg.norm(self.W - W_antes)))

        y_pred_te = self.prever(X_te)
        mc = confusion_matrix(y_te, y_pred_te, labels=list(range(dados.n_classes)))

        return ResultadoTreino(
            modelo_nome="Perceptron (NumPy)",
            ativacao=self.ativacao,
            acuracia_treino=historico_acc_tr[-1],
            acuracia_teste=historico_acc_te[-1],
            perda_final=historico_perda[-1],
            matriz_confusao=mc,
            historico_perda=historico_perda,
            historico_acc_treino=historico_acc_tr,
            historico_acc_teste=historico_acc_te,
            historico_W=historico_W,
            historico_b=historico_b,
            normas_variacao={"Camada de Saída": normas_camada},
            pesos_iniciais=historico_W[0],
            pesos_finais=historico_W[-1],
            nomes_atributos=dados.nomes_atributos,
            nomes_classes=dados.nomes_classes,
            fronteira_info={
                "X_treino": X_tr,
                "y_treino": y_tr,
            },
        )
