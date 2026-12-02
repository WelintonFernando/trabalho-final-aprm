"""Modelos de redes neurais e registro do histórico de pesos e bias."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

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

    def prever_detalhado(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (classes_preditas, probabilidades_por_classe) para novos registros."""
        saida = self.forward(X)
        if self.n_saidas == 1:
            limiar = 0.0 if self.ativacao == "tanh" else 0.5
            classes = (saida.ravel() >= limiar).astype(int)
            if self.ativacao == "tanh":
                p1 = np.clip((saida.ravel() + 1.0) / 2.0, 0.0, 1.0)
            else:
                p1 = np.clip(saida.ravel(), 0.0, 1.0)
            probs = np.column_stack([1.0 - p1, p1])
            return classes, probs

        classes = np.argmax(saida, axis=1)
        z = X @ self.W + self.b
        z_est = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(np.clip(z_est, -60.0, 60.0))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return classes, probs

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


def _criar_ativacao_torch(nome: str) -> nn.Module:
    if nome == "sigmoide":
        return nn.Sigmoid()
    if nome == "tanh":
        return nn.Tanh()
    if nome == "relu":
        return nn.ReLU()
    if nome == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ErroModelo(f"Ativação desconhecida para PyTorch: '{nome}'.")


class MLPTorch:
    """Perceptron Multicamadas (MLP) configurável em PyTorch."""

    ATIVACOES_PERMITIDAS = {"sigmoide", "tanh", "relu", "leaky_relu"}

    def __init__(
        self,
        n_entradas: int,
        n_classes: int,
        camadas_ocultas: int = 1,
        neuronios_oculta: int = 16,
        ativacao: str = "relu",
        taxa_aprendizado: float = 0.1,
        epocas: int = 50,
        tamanho_lote: int = 16,
        seed: int = 42,
    ):
        if ativacao == "degrau":
            raise ErroModelo(
                "A função degrau não é permitida no MLP porque sua derivada é nula, "
                "impedindo o aprendizado por gradiente (backpropagation)."
            )
        if ativacao not in self.ATIVACOES_PERMITIDAS:
            raise ErroModelo(
                f"Ativação '{ativacao}' não é permitida para o MLP. "
                "Escolha entre: sigmoide, tanh, relu ou leaky_relu."
            )
        if not (1 <= camadas_ocultas <= 5):
            raise ErroModelo("O número de camadas ocultas deve estar entre 1 e 5.")
        if not (2 <= neuronios_oculta <= 256):
            raise ErroModelo("O número de neurônios por camada oculta deve estar entre 2 e 256.")
        if not (0.0001 <= taxa_aprendizado <= 10.0):
            raise ErroModelo("A taxa de aprendizado deve estar entre 0,0001 e 10,0.")
        if not (1 <= epocas <= 200):
            raise ErroModelo("O número de épocas para o MLP deve estar entre 1 e 200.")
        if tamanho_lote < 1:
            raise ErroModelo("O tamanho do lote deve ser pelo menos 1.")

        self.n_entradas = n_entradas
        self.n_classes = n_classes
        self.camadas_ocultas = camadas_ocultas
        self.neuronios_oculta = neuronios_oculta
        self.ativacao = ativacao
        self.taxa = taxa_aprendizado
        self.epocas = epocas
        self.tamanho_lote = tamanho_lote
        self.seed = seed

    def _construir_rede(self) -> tuple[nn.Sequential, list[tuple[str, nn.Linear]]]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        modulos: list[nn.Module] = []
        camadas_lineares: list[tuple[str, nn.Linear]] = []

        dim_atual = self.n_entradas
        for i in range(self.camadas_ocultas):
            camada = nn.Linear(dim_atual, self.neuronios_oculta)
            modulos.append(camada)
            modulos.append(_criar_ativacao_torch(self.ativacao))
            camadas_lineares.append((f"Camada Oculta {i + 1}", camada))
            dim_atual = self.neuronios_oculta

        camada_saida = nn.Linear(dim_atual, self.n_classes)
        modulos.append(camada_saida)
        camadas_lineares.append(("Camada de Saída", camada_saida))

        return nn.Sequential(*modulos), camadas_lineares

    def treinar(self, dados: ConjuntoDados) -> ResultadoTreino:
        rede, camadas_lineares = self._construir_rede()
        criterio = nn.CrossEntropyLoss()
        otimizador = torch.optim.SGD(rede.parameters(), lr=self.taxa)

        X_tr_t = torch.tensor(dados.X_treino, dtype=torch.float32)
        y_tr_t = torch.tensor(dados.y_treino, dtype=torch.long)
        X_te_t = torch.tensor(dados.X_teste, dtype=torch.float32)
        y_te_t = torch.tensor(dados.y_teste, dtype=torch.long)

        gerador = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=self.tamanho_lote,
            shuffle=True,
            generator=gerador,
        )

        # Acompanhamos a 1ª camada oculta para tabela e gráfico de trajetória
        primeira_camada = camadas_lineares[0][1]

        def _avaliar():
            rede.eval()
            with torch.no_grad():
                logits_tr = rede(X_tr_t)
                perda = float(criterio(logits_tr, y_tr_t).item())
                acc_tr = float((logits_tr.argmax(dim=1) == y_tr_t).float().mean().item())
                logits_te = rede(X_te_t)
                acc_te = float((logits_te.argmax(dim=1) == y_te_t).float().mean().item())
            return perda, acc_tr, acc_te

        historico_W = [primeira_camada.weight.detach().cpu().numpy().T.copy()]
        historico_b = [primeira_camada.bias.detach().cpu().numpy().copy()]
        perda0, acc_tr0, acc_te0 = _avaliar()
        historico_perda = [perda0]
        historico_acc_tr = [acc_tr0]
        historico_acc_te = [acc_te0]
        normas_variacao: dict[str, list[float]] = {nome: [] for nome, _ in camadas_lineares}

        for _ in range(self.epocas):
            pesos_antes = {
                nome: camada.weight.detach().cpu().numpy().copy()
                for nome, camada in camadas_lineares
            }

            rede.train()
            for X_lote, y_lote in loader:
                otimizador.zero_grad()
                saida = rede(X_lote)
                perda = criterio(saida, y_lote)
                perda.backward()
                otimizador.step()

            historico_W.append(primeira_camada.weight.detach().cpu().numpy().T.copy())
            historico_b.append(primeira_camada.bias.detach().cpu().numpy().copy())

            perda_ep, acc_tr_ep, acc_te_ep = _avaliar()
            historico_perda.append(perda_ep)
            historico_acc_tr.append(acc_tr_ep)
            historico_acc_te.append(acc_te_ep)

            for nome, camada in camadas_lineares:
                W_atual = camada.weight.detach().cpu().numpy()
                normas_variacao[nome].append(float(np.linalg.norm(W_atual - pesos_antes[nome])))

        rede.eval()
        with torch.no_grad():
            y_pred_te = rede(X_te_t).argmax(dim=1).cpu().numpy()

        self.rede_treinada = rede
        mc = confusion_matrix(dados.y_teste, y_pred_te, labels=list(range(dados.n_classes)))

        return ResultadoTreino(
            modelo_nome=f"MLP ({self.camadas_ocultas}x{self.neuronios_oculta})",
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
            normas_variacao=normas_variacao,
            pesos_iniciais=historico_W[0],
            pesos_finais=historico_W[-1],
            nomes_atributos=dados.nomes_atributos,
            nomes_classes=dados.nomes_classes,
            fronteira_info=None,
        )

    def prever_detalhado(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (classes_preditas, probabilidades_softmax) para novos registros."""
        if not hasattr(self, "rede_treinada"):
            raise ErroModelo("O modelo MLP precisa ser treinado antes de fazer previsões.")
        self.rede_treinada.eval()
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            logits = self.rede_treinada(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            classes = np.argmax(probs, axis=1)
        return classes, probs


class CNNTorch:
    """Rede Neural Convolucional (CNN) simples com 1 camada convolucional em PyTorch."""

    ATIVACOES_PERMITIDAS = {"sigmoide", "tanh", "relu", "leaky_relu"}

    def __init__(
        self,
        formato_imagem: tuple[int, int],
        n_classes: int,
        num_filtros: int = 4,
        tamanho_kernel: int = 3,
        ativacao: str = "relu",
        taxa_aprendizado: float = 0.1,
        epocas: int = 15,
        tamanho_lote: int = 32,
        seed: int = 42,
    ):
        if ativacao == "degrau":
            raise ErroModelo(
                "A função degrau não é permitida na CNN porque sua derivada é nula, "
                "impedindo o aprendizado por gradiente."
            )
        if ativacao not in self.ATIVACOES_PERMITIDAS:
            raise ErroModelo(
                f"Ativação '{ativacao}' não é permitida para a CNN. "
                "Escolha entre: relu, leaky_relu, sigmoide ou tanh."
            )
        if not (2 <= num_filtros <= 32):
            raise ErroModelo("O número de filtros da CNN deve estar entre 2 e 32.")
        if not (2 <= tamanho_kernel <= 5):
            raise ErroModelo("O tamanho do kernel da CNN deve estar entre 2 e 5.")
        if not (0.0001 <= taxa_aprendizado <= 10.0):
            raise ErroModelo("A taxa de aprendizado deve estar entre 0,0001 e 10,0.")
        if not (1 <= epocas <= 30):
            raise ErroModelo("O número de épocas para a CNN deve estar entre 1 e 30.")
        if tamanho_lote < 1:
            raise ErroModelo("O tamanho do lote deve ser pelo menos 1.")

        self.formato_imagem = formato_imagem
        self.n_classes = n_classes
        self.num_filtros = num_filtros
        self.tamanho_kernel = tamanho_kernel
        self.ativacao = ativacao
        self.taxa = taxa_aprendizado
        self.epocas = epocas
        self.tamanho_lote = tamanho_lote
        self.seed = seed

    def _construir_rede(self) -> tuple[nn.Module, nn.Conv2d, nn.Linear]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        h, w = self.formato_imagem
        conv = nn.Conv2d(
            in_channels=1,
            out_channels=self.num_filtros,
            kernel_size=self.tamanho_kernel,
            padding=self.tamanho_kernel // 2,
        )
        ativ = _criar_ativacao_torch(self.ativacao)
        pool = nn.MaxPool2d(kernel_size=2)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, h, w)
            saida_conv = pool(ativ(conv(dummy)))
            flat_dim = int(np.prod(saida_conv.shape[1:]))

        densa = nn.Linear(flat_dim, self.n_classes)

        class _RedeCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = conv
                self.ativ = ativ
                self.pool = pool
                self.flatten = nn.Flatten()
                self.densa = densa

            def forward(self, x):
                x = self.pool(self.ativ(self.conv(x)))
                x = self.flatten(x)
                return self.densa(x)

        return _RedeCNN(), conv, densa

    def treinar(self, dados: ConjuntoDados) -> ResultadoTreino:
        if dados.tipo != "imagem" or dados.formato_imagem is None:
            raise ErroModelo(
                "A CNN requer uma base de imagens (ex.: Dígitos 8x8). "
                "A base selecionada é tabular."
            )

        h, w = dados.formato_imagem
        rede, conv, densa = self._construir_rede()
        criterio = nn.CrossEntropyLoss()
        otimizador = torch.optim.SGD(rede.parameters(), lr=self.taxa)

        X_tr_t = torch.tensor(dados.X_treino.reshape(-1, 1, h, w), dtype=torch.float32)
        y_tr_t = torch.tensor(dados.y_treino, dtype=torch.long)
        X_te_t = torch.tensor(dados.X_teste.reshape(-1, 1, h, w), dtype=torch.float32)
        y_te_t = torch.tensor(dados.y_teste, dtype=torch.long)

        gerador = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=self.tamanho_lote,
            shuffle=True,
            generator=gerador,
        )

        def _kernels_achatados() -> np.ndarray:
            # (num_filtros, 1, kH, kW) -> (kH*kW, num_filtros) para tabela e trajetória
            k = conv.weight.detach().cpu().numpy()[:, 0, :, :]
            return k.reshape(self.num_filtros, -1).T.copy()

        def _kernels_3d() -> np.ndarray:
            return conv.weight.detach().cpu().numpy()[:, 0, :, :].copy()

        def _avaliar():
            rede.eval()
            with torch.no_grad():
                logits_tr = rede(X_tr_t)
                perda = float(criterio(logits_tr, y_tr_t).item())
                acc_tr = float((logits_tr.argmax(dim=1) == y_tr_t).float().mean().item())
                logits_te = rede(X_te_t)
                acc_te = float((logits_te.argmax(dim=1) == y_te_t).float().mean().item())
            return perda, acc_tr, acc_te

        kernels_iniciais = _kernels_3d()
        historico_W = [_kernels_achatados()]
        historico_b = [conv.bias.detach().cpu().numpy().copy()]
        perda0, acc_tr0, acc_te0 = _avaliar()
        historico_perda = [perda0]
        historico_acc_tr = [acc_tr0]
        historico_acc_te = [acc_te0]
        normas_variacao: dict[str, list[float]] = {
            "Camada Convolucional": [],
            "Camada Densa": [],
        }

        for _ in range(self.epocas):
            w_conv_antes = conv.weight.detach().cpu().numpy().copy()
            w_densa_antes = densa.weight.detach().cpu().numpy().copy()

            rede.train()
            for X_lote, y_lote in loader:
                otimizador.zero_grad()
                saida = rede(X_lote)
                perda = criterio(saida, y_lote)
                perda.backward()
                otimizador.step()

            historico_W.append(_kernels_achatados())
            historico_b.append(conv.bias.detach().cpu().numpy().copy())

            perda_ep, acc_tr_ep, acc_te_ep = _avaliar()
            historico_perda.append(perda_ep)
            historico_acc_tr.append(acc_tr_ep)
            historico_acc_te.append(acc_te_ep)

            normas_variacao["Camada Convolucional"].append(
                float(np.linalg.norm(conv.weight.detach().cpu().numpy() - w_conv_antes))
            )
            normas_variacao["Camada Densa"].append(
                float(np.linalg.norm(densa.weight.detach().cpu().numpy() - w_densa_antes))
            )

        kernels_finais = _kernels_3d()
        rede.eval()
        with torch.no_grad():
            y_pred_te = rede(X_te_t).argmax(dim=1).cpu().numpy()

        self.rede_treinada = rede
        mc = confusion_matrix(dados.y_teste, y_pred_te, labels=list(range(dados.n_classes)))
        k_nomes = [f"k[{r},{c}]" for r in range(self.tamanho_kernel) for c in range(self.tamanho_kernel)]

        return ResultadoTreino(
            modelo_nome=f"CNN ({self.num_filtros} filtros {self.tamanho_kernel}x{self.tamanho_kernel})",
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
            normas_variacao=normas_variacao,
            pesos_iniciais=kernels_iniciais,
            pesos_finais=kernels_finais,
            nomes_atributos=k_nomes,
            nomes_classes=dados.nomes_classes,
            fronteira_info=None,
        )

    def prever_detalhado(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (classes_preditas, probabilidades_softmax) para imagens achatadas."""
        if not hasattr(self, "rede_treinada"):
            raise ErroModelo("O modelo CNN precisa ser treinado antes de fazer previsões.")
        h, w = self.formato_imagem
        self.rede_treinada.eval()
        with torch.no_grad():
            X_t = torch.tensor(X.reshape(-1, 1, h, w), dtype=torch.float32)
            logits = self.rede_treinada(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            classes = np.argmax(probs, axis=1)
        return classes, probs
