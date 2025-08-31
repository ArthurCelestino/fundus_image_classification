# fundus_image_classification
Repositório contendo os códigos utilizados durante a Monografia, sob orientação do Dr. Pedro Henrique Lopes Silva, com o tema:  CLASSIFICAÇÃO DE GLAUCOMA EM IMAGENS DE FUNDO DE OLHO

### Descrição arquivos
- VitTrain: Arquivo contendo o treinamento do modelo ViT utilizado, utilizando a biblioteca transformers e a classe Trainer para facilitar e abstrair o processo
- MaxVitTrain: Arquivo do treinamento do modelo MaxVit, esse já utilizando pytorch mais puro, utilizando assim apenas o checkpoint do mesmo
- FinalVotation: Arquivo que realiza ambas as votações propostas, e metrifíca ambas:
  - Soft Voting (Votação por médias)
  - Hard Voting (Votação por maioria
- CnnsTrain: Arquivo contendo o treinamento de todas CNN's. É necessário alterar a linha contendo o modelo na célula do create_model, para cada uma das opções de modelo importadas
