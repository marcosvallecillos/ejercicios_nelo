import torch
import numpy as np
# ======= Indexacion y slicing  =========

#1 
print("=============EJERCICIO 1 ==============")
tensor1d = torch.tensor([0,1,2,3,4,5,6,7,8,9])

print(tensor1d[2:5])

#2
print("=============EJERCICIO 2 ==============")
tensor = torch.tensor([[1, 2, 3],
                        [4, 5, 6],
                        [7, 8, 9]])

print("Tensor original:\n", tensor)
print("\n")

element = tensor[1, 2]
print("\nElemento en la segunda fila , tercera columna :", element)
print("\n")
#3
print("=============EJERCICIO 3 ==============")
tensor2d = torch.rand(2,3)
print(tensor2d)
print("Extraer la primera columna")
print(tensor2d[:,0])
#4 
print("=============EJERCICIO 4 ==============")
print("Tensor 3d con forma de 2,3,4")
tensor2d = np.arange(24).reshape(2,3,4)
subtensor = tensor2d[:,1:,2]
print(tensor2d)
print("Extrayendo de la segunda dimension las dos primeras columnas de la tercera dimension: ")
print(subtensor)

#5
print("=============EJERCICIO 5 ==============")
tensor2d = torch.randint(1, 24, (5,5))
print(tensor2d)

tensor2d[1:4, 1:4] = 0
print("Remplazando el tamaño 3,3 por ceros")
print(tensor2d)

#6
print("=============EJERCICIO 6 ==============")

tensor2d = torch.randint(0, 10, (1,10))
print("Tensor original:")
print(tensor2d)
tensor1d = tensor2d.flatten()  
tensor_invertido = torch.flip(tensor1d, [0])  

print("Tensor invertido:")
print(tensor_invertido)

print("=============EJERCICIO 7 ==============")

tensor4d = torch.randint(0, 100, (2, 3, 4, 5))  # ✓ Enteros aleatorios
print("Tensor original:")
print(tensor4d)
extraer = tensor4d[0::2, :, 1::2, :]

print("\nTensor extraído:")
print(f"Forma: {extraer.shape}")  # Debería ser (1, 3, 2, 5)
print(extraer)

print("=============VERIFICACIÓN==============")

tensor4d = torch.randint(0, 100, (2, 3, 4, 5))
extraer = tensor4d[0::2, :, 1::2, :]
print("\n\nTensor extraído (solo índices 1 y 3 de dim2):")
print(extraer)

