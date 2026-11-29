# Aplicação Flask para Análise de Redes Neurais (Perceptron, MLP e CNN)

Aplicação web desenvolvida em **Flask** para treinar e inspecionar o comportamento interno de redes neurais (**Perceptron** em NumPy, **MLP** e **CNN** em PyTorch), exibindo métricas, matriz de confusão, evolução dos pesos e bias época a época, norma da variação por camada, fronteira de decisão do Perceptron, mapa de calor de pesos (MLP) e filtros convolucionais antes/depois (CNN).

## Estrutura do Projeto

- `app.py` — Rotas Flask (`GET /` e `POST /`) e orquestração do treinamento.
- `modelos.py` — Implementação do `PerceptronNumPy` (do zero em NumPy), `MLPTorch` e `CNNTorch` (PyTorch), com registro completo do histórico de pesos e bias desde a época 0.
- `dados.py` — Carregamento das bases embutidas (`Iris`, `Breast Cancer`, `Dígitos 8x8`), leitura/validação de CSV exclusivo, divisão treino/teste estratificada e pré-processamento sem vazamento de dados (`StandardScaler` ajustado apenas no treino; imagens escaladas para `[0, 1]`).
- `graficos.py` — Geração dos gráficos (Matplotlib em base64) e tabela de parâmetros com variação total (`Δ`).
- `templates/index.html` — Interface web com formulário de configuração, indicador de carregamento e exibição dos resultados.
- `requirements.txt` — Dependências do projeto.

## Instalação e Execução (Máquina Limpa)

1. Crie e ative um ambiente virtual Python (recomendado Python 3.10+):

```bash
python -m venv .venv
```

No Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

No Linux/macOS:
```bash
source .venv/bin/activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Execute a aplicação:

```bash
python app.py
```

4. Acesse no navegador: `http://127.0.0.1:5000`

## Bases de Dados Suportadas

- **Iris**: tabular, 3 classes (`Perceptron` e `MLP`).
- **Câncer de Mama (Breast Cancer)**: tabular, 2 classes (`Perceptron` e `MLP`).
- **Dígitos 8x8 (`load_digits`)**: imagens 8×8, 10 classes (`CNN`, além de `Perceptron` e `MLP` com pixels achatados).
- **CSV exclusivo (upload)**: arquivo `.csv` com separador `,` ou `;`, sem valores ausentes, com todos os atributos numéricos e a **última coluna representando a classe**.

## Regras de Modelos e Ativações

- **Perceptron (NumPy)**: aceita `degrau` (regra clássica), `sigmoide` e `tanh` (regra delta). Máximo de 200 épocas.
- **MLP (PyTorch)**: aceita `sigmoide`, `tanh`, `relu` e `leaky_relu` (`degrau` bloqueado por possuir derivada nula). Camadas ocultas (1 a 5) e neurônios (2 a 256) configuráveis. Máximo de 200 épocas.
- **CNN (PyTorch)**: aceita apenas bases de imagem (`Dígitos 8x8`) e ativações `relu`, `leaky_relu`, `sigmoide` e `tanh`. 1 camada convolucional configurável (número de filtros e tamanho do kernel) + pooling + camada densa. Máximo de 30 épocas.
