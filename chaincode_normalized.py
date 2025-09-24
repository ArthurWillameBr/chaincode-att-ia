import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from utils import normalizeImage, verifyNeighborhood

def normalize_chaincode(chaincode, target_length=256):
    """
    Normaliza uma sequência de chain code para um comprimento alvo.
    
    Args:
        chaincode: Lista com os códigos da cadeia
        target_length: Comprimento alvo (padrão: 256)
    
    Returns:
        chaincode_normalizado: Array numpy com o chain code normalizado
    """
    chaincode = np.array(chaincode)
    original_length = len(chaincode)
    
    if original_length == 0:
        return np.zeros(target_length)
    
    if original_length == target_length:
        return chaincode
    
    # Estratégia: Interpolação linear para redimensionar
    # Criar índices para interpolação
    original_indices = np.linspace(0, original_length - 1, original_length)
    target_indices = np.linspace(0, original_length - 1, target_length)
    
    # Interpolar os valores
    normalized_chaincode = np.interp(target_indices, original_indices, chaincode)
    
    # Arredondar para valores inteiros (chain codes são inteiros de 0-3)
    normalized_chaincode = np.round(normalized_chaincode).astype(int)
    
    return normalized_chaincode

def extract_chaincode_from_image(image_path, dim=(300, 300)):
    """
    Extrai o chain code de uma única imagem.
    
    Args:
        image_path: Caminho para a imagem
        dim: Dimensões para redimensionar a imagem
    
    Returns:
        chaincode: Lista com os códigos da cadeia extraídos
    """
    ChainCode = []
    SignalLength = []
    counter = 0
    
    image = cv2.imread(image_path)
    if image is None:
        return []
    
    image = cv2.resize(image, dim, interpolation=cv2.INTER_AREA)
    
    # Binarização da imagem
    imageBin = 255 - image[:, :, 0]
    newIm = np.zeros(np.shape(imageBin))
    kernel = np.ones((3, 3), np.uint8)
    
    newIm = normalizeImage((imageBin > 100) * 1)
    
    # Detecção de bordas
    newIm = cv2.dilate(newIm, kernel, iterations=1) - newIm
    newIm = cv2.resize(newIm, dim, interpolation=cv2.INTER_AREA)
    
    # Encontrar ponto inicial (primeiro pixel branco)
    max_xy = np.where(newIm == 255)
    if len(max_xy[0]) == 0:
        return []
    
    startPoint = (max_xy[0][0], max_xy[1][0])
    
    # Extrair chain code
    point = verifyNeighborhood(newIm, startPoint, 4, counter=counter, 
                              ChainCode=ChainCode, SignalLenght=SignalLength)
    
    while point != startPoint and point is not None:
        point = verifyNeighborhood(newIm, point, 4, counter=counter,
                                  ChainCode=ChainCode, SignalLenght=SignalLength)
        if point is None:
            break
    
    return ChainCode

def process_all_images(path, target_length=256):
    """
    Processa todas as imagens em um diretório e normaliza os chain codes.
    
    Args:
        path: Caminho para o diretório com as imagens
        target_length: Comprimento alvo para normalização
    
    Returns:
        dataset: DataFrame com chain codes normalizados
        original_chaincodes: Lista com chain codes originais
        filenames: Lista com nomes dos arquivos
    """
    all_normalized_chaincodes = []
    all_original_chaincodes = []
    all_filenames = []
    
    print(f"Processando imagens no diretório: {path}")
    print(f"Comprimento alvo: {target_length}")
    
    # Obter lista de arquivos de imagem
    image_files = []
    for r, d, f in os.walk(path):
        for filename in f:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(r, filename))
    
    print(f"Encontradas {len(image_files)} imagens")
    
    for i, image_path in enumerate(image_files):
        print(f"Processando imagem {i+1}/{len(image_files)}: {os.path.basename(image_path)}")
        
        # Extrair chain code original
        original_chaincode = extract_chaincode_from_image(image_path)
        
        if len(original_chaincode) > 0:
            # Normalizar chain code
            normalized_chaincode = normalize_chaincode(original_chaincode, target_length)
            
            all_original_chaincodes.append(original_chaincode)
            all_normalized_chaincodes.append(normalized_chaincode)
            all_filenames.append(os.path.basename(image_path))
            
            print(f"  - Comprimento original: {len(original_chaincode)}")
            print(f"  - Comprimento normalizado: {len(normalized_chaincode)}")
        else:
            print(f"  - AVISO: Não foi possível extrair chain code desta imagem")
    
    # Criar DataFrame
    dataset_data = {'filename': all_filenames}
    
    # Adicionar colunas para cada posição do chain code normalizado
    for i in range(target_length):
        dataset_data[f'chaincode_{i}'] = [chaincode[i] for chaincode in all_normalized_chaincodes]
    
    dataset = pd.DataFrame(dataset_data)
    
    return dataset, all_original_chaincodes, all_filenames

def visualize_comparison(original_chaincodes, normalized_chaincodes, filenames, num_samples=5):
    """
    Visualiza a comparação entre chain codes originais e normalizados.
    
    Args:
        original_chaincodes: Lista com chain codes originais
        normalized_chaincodes: Lista com chain codes normalizados
        filenames: Lista com nomes dos arquivos
        num_samples: Número de amostras para visualizar
    """
    num_samples = min(num_samples, len(original_chaincodes))
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(15, 3*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Plot original
        axes[i, 0].plot(original_chaincodes[i], 'b-', linewidth=2)
        axes[i, 0].set_title(f'Original - {filenames[i]}\nComprimento: {len(original_chaincodes[i])}')
        axes[i, 0].set_xlabel('Posição')
        axes[i, 0].set_ylabel('Chain Code')
        axes[i, 0].grid(True, alpha=0.3)
        
        # Plot normalizado
        axes[i, 1].plot(normalized_chaincodes[i], 'r-', linewidth=2)
        axes[i, 1].set_title(f'Normalizado - {filenames[i]}\nComprimento: {len(normalized_chaincodes[i])}')
        axes[i, 1].set_xlabel('Posição')
        axes[i, 1].set_ylabel('Chain Code')
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Função principal que executa todo o pipeline.
    """
    # Configurações
    path = './numbers/number1/'
    target_length = 256
    
    print("=== PROCESSAMENTO DE CHAIN CODES ===")
    print("Objetivo: Normalizar sequências de chain codes para comprimento uniforme")
    print(f"Comprimento alvo: {target_length}")
    print()
    
    # Processar todas as imagens
    dataset, original_chaincodes, filenames = process_all_images(path, target_length)
    
    print(f"\n=== RESULTADOS ===")
    print(f"Total de imagens processadas: {len(original_chaincodes)}")
    print(f"Dataset shape: {dataset.shape}")
    print(f"Colunas: {dataset.shape[1]} (1 filename + {target_length} chain codes)")
    
    # Salvar dataset em CSV
    csv_filename = 'chaincode_dataset.csv'
    dataset.to_csv(csv_filename, index=False)
    print(f"\nDataset salvo em: {csv_filename}")
    
    # Salvar dataset em NPY (formato NumPy)
    npy_filename = 'chaincode_dataset.npy'
    chaincode_matrix = dataset.iloc[:, 1:].values  # Remove coluna filename
    np.save(npy_filename, chaincode_matrix)
    print(f"Matriz de chain codes salva em: {npy_filename}")
    
    # Visualizar comparação
    print("\n=== VISUALIZAÇÃO ===")
    print("Comparando sequências originais vs normalizadas...")
    
    # Criar lista de chain codes normalizados para visualização
    normalized_chaincodes = []
    for i in range(len(original_chaincodes)):
        normalized = normalize_chaincode(original_chaincodes[i], target_length)
        normalized_chaincodes.append(normalized)
    
    visualize_comparison(original_chaincodes, normalized_chaincodes, filenames)
    
    # Estatísticas do dataset
    print("\n=== ESTATÍSTICAS ===")
    print("Comprimentos originais:")
    original_lengths = [len(chaincode) for chaincode in original_chaincodes]
    print(f"  - Mínimo: {min(original_lengths)}")
    print(f"  - Máximo: {max(original_lengths)}")
    print(f"  - Média: {np.mean(original_lengths):.1f}")
    print(f"  - Desvio padrão: {np.std(original_lengths):.1f}")
    
    print(f"\nTodos os chain codes normalizados têm comprimento: {target_length}")
    
    return dataset, original_chaincodes, normalized_chaincodes

if __name__ == "__main__":
    dataset, original_chaincodes, normalized_chaincodes = main()
