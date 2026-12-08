# Classificação de defeitos em aço

Protótipo de apoio à inspeção visual de aço laminado: recebe um recorte com defeito e classifica seu tipo utilizando descritores de textura e SVM.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Marc0sAntonio/classificacao-defeitos-aco/blob/main/notebooks/classificacao_defeitos.ipynb)

## Executar

1. Abra o notebook pelo botão acima. CPU é suficiente.
2. Execute as células em ordem, ou selecione **Ambiente de execução → Executar tudo**.
3. O notebook instala dependências, baixa a NEU-CLS da fonte indicada pelos autores e realiza os experimentos.
4. Examine a comparação de validação, a avaliação final e a matriz de confusão.
5. Use uma imagem reservada de teste ou a célula opcional de upload para demonstrar a classificação.
6. Baixe `resultados.zip` ao terminar. O armazenamento da sessão do Colab é temporário.

Se o Google Drive limitar o download automático, baixe `NEU-CLS.rar` pela [página oficial](https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm) e utilize o upload alternativo do notebook. Escolha **NEU-CLS**, não NEU-DET nem NEU-CLS-64.

## Problema e limites

As seis classes são fissuração, inclusão, mancha, superfície com cavidades, carepa de laminação e risco. A base possui 1800 imagens em tons de cinza de 200 × 200 pixels, 300 por classe.

A aplicação classifica o defeito de um recorte. Não localiza defeitos, não contém classe saudável e não determina se uma peça é segura ou aceitável. Imagens de outras câmeras e condições não têm desempenho garantido.

## Método e protocolo

- SVM com kernel RBF em três configurações: LBP, GLCM e concatenação LBP + GLCM.
- LBP uniforme: 24 vizinhos, raio 3, histograma de 26 atributos.
- GLCM: 32 níveis, distâncias 1/2/4 e quatro ângulos; média e desvio de cinco propriedades (10 atributos).
- Remoção de duplicatas exatas por conteúdo de pixels antes das divisões; conflito de rótulos interrompe a execução.
- 80% para desenvolvimento e 20% de teste reservado, com estratificação e semente 42.
- Validação cruzada estratificada de cinco folds somente no desenvolvimento. A normalização fica dentro do Pipeline.
- Mesma busca de C e gamma para as três configurações; seleção pelo F1 macro médio de validação.
- Somente a configuração selecionada é avaliada no teste. Não reajuste decisões após observar o teste.

O desvio entre folds é descritivo, não um intervalo de confiança nem prova de diferença significativa. A seleção entre várias configurações pode tornar a melhor média de validação otimista; o teste reservado oferece a avaliação final.

Não há identificação de peça/lote neste protocolo. Remover duplicatas exatas não elimina imagens quase idênticas nem dependência de aquisição. A avaliação mede generalização dentro da base, não para uma fábrica independente. Antes de alegar uso industrial, é necessária avaliação por peça/lote e em aquisições externas.

## Resultados e reprodução

O notebook gera `particoes.csv`, auditoria de duplicatas, resultados completos da busca, comparação de validação, métricas e previsões de teste, matriz de confusão, resumo JSON e versões do ambiente. Não há métricas inventadas ou resultados pré-preenchidos. Execute o notebook para produzi-los.

Os intervalos de dependências estão em `requirements.txt`; cada execução salva `pip freeze` para registrar as versões efetivamente utilizadas. As partições exportadas permitem verificar quais imagens foram avaliadas.

## Organização

```text
notebooks/classificacao_defeitos.ipynb  # execução e demonstração
src/steel.py                           # descritores, treinamento e inferência
requirements.txt                      # dependências
README.md                             # documentação e referência
```

## Execução local

Também é possível executar o projeto localmente, sem utilizar o Google Colab.

### 1. Clonar o repositório
```bash
git clone https://github.com/Marc0sAntonio/classificacao-defeitos-aco.git
cd classificacao-defeitos-aco
```
### 2. Criar um ambiente virtual

Recomenda-se utilizar um ambiente virtual para isolar as dependências do projeto.

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instalar as dependências

Com o ambiente virtual ativado, execute:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Obter a base de dados

Baixe a base <a href="https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm">NEU-CLS</a> pela página oficial dos autores.

Utilize a versão NEU-CLS, e não NEU-DET ou NEU-CLS-64.

Siga as instruções de organização dos arquivos e extração indicadas no notebook.

### 5. Executar o projeto

Abra o notebook:

```bash
jupyter notebook notebooks/classificacao_defeitos.ipynb
```

Se o Jupyter não estiver instalado no ambiente, instale-o com:

```bash
pip install notebook
```

Execute as células em ordem para realizar o processamento, treinamento, validação e avaliação do modelo.

### 6. Desativar o ambiente virtual

Ao terminar:

```bash
deactivate
```

Observação: os resultados e arquivos gerados são salvos conforme os caminhos definidos no notebook. A execução local exige que a base NEU-CLS esteja disponível e corretamente configurada.

## Base e referência científica

Song, Kechen; Yan, Yunhui. **A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects**. *Applied Surface Science*, 285, 858–864, 2013. DOI: [10.1016/j.apsusc.2013.09.002](https://doi.org/10.1016/j.apsusc.2013.09.002).

O artigo apresenta a construção da base NEU. A página dos autores fornece os downloads e solicita citação. Não foi identificada licença explícita de redistribuição nessa página; este repositório não redistribui as imagens e não atribui a elas uma licença própria.
