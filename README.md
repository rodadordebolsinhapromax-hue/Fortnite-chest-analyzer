# Fortnite Auto Chest Analyzer

Aplicativo web em Streamlit para analisar capturas de tela enviadas pelo usuário usando um modelo YOLO treinado.

## Arquivos
- `app.py`: aplicativo Streamlit.
- `requirements.txt`: dependências instaladas pela hospedagem.

## Executar localmente
Requer Python 3.10 ou superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Publicar no Streamlit Community Cloud
1. Crie um repositório no GitHub e envie `app.py` e `requirements.txt`.
2. Entre em https://share.streamlit.io/ com sua conta GitHub.
3. Crie um app, selecione o repositório e escolha `app.py` como arquivo principal.
4. Clique em Deploy.
5. No aplicativo publicado, envie seu modelo YOLO `.pt` e uma captura de tela.

## Observações
- O modelo `.pt` não está incluído; envie-o pelo campo de upload do aplicativo depois de publicado.
- O aplicativo analisa imagens enviadas. Ele não acessa a memória do Fortnite nem controla o jogo.
- Modelos YOLO podem ser grandes; a hospedagem pode ter limites de memória, tempo de execução e tamanho de upload.
