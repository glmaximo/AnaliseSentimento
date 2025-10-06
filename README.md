from transformers import pipeline
import os
import matplotlib.pyplot as plt

# Configuração do arquivo
caminho_arquivo = r"C:\Users\tutor18.ead\Downloads\reddit_r\comentarios_clean.txt"

# Verificação do arquivo
if not os.path.exists(caminho_arquivo):
    print(f"Arquivo não encontrado: {caminho_arquivo}")
    exit()

# Carregar comentários
with open(caminho_arquivo, "r", encoding="utf-8") as f:
    comentarios = [linha.strip() for linha in f.readlines() if linha.strip()]

print(f"Comentários encontrados: {len(comentarios)}")

# Configurar modelo de análise
classificador = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# Dicionário de classificação
categorias = {
    "1 star": "Negativo",
    "2 stars": "Negativo",
    "3 stars": "Neutro",
    "4 stars": "Positivo",
    "5 stars": "Positivo"
}

contagem = {"Negativo": 0, "Neutro": 0, "Positivo": 0}

# Processamento
print("Analisando sentimentos...")
for comentario in comentarios:
    try:
        resultado = classificador(comentario[:512])[0]
        contagem[categorias[resultado['label']]] += 1
    except Exception as e:
        print(f"Erro ao processar: {str(e)}")

# Configuração do gráfico
plt.figure(figsize=(10, 6))
cores = ["#ff6b6b", "#ffd166", "#06d6a0"]  # Vermelho, Amarelo, Verde

# Criar gráfico de colunas
barras = plt.bar(
    contagem.keys(),
    contagem.values(),
    color=cores,
    edgecolor='black',
    width=0.7
)

# Personalização
plt.title("Distribuição de Sentimentos em Comentários", fontsize=14, pad=20)
plt.xlabel("Categoria", fontsize=12)
plt.ylabel("Quantidade", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Adicionar valores nas colunas
total = sum(contagem.values())
for barra in barras:
    altura = barra.get_height()
    plt.text(
        barra.get_x() + barra.get_width()/2,
        altura + 0.5,
        f"{altura}\n({altura/total:.1%})",
        ha='center',
        va='bottom',
        fontsize=10
    )

# Ajustar layout e mostrar
plt.tight_layout()
plt.savefig("sentimentos_barras.png", dpi=300)
plt.show()

print("\nResumo:")
for categoria, quantidade in contagem.items():
    print(f"{categoria}: {quantidade} ({quantidade/total:.1%})")

